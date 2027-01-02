# BLAS Level-2: matrix-vector. gemv (y = α·op(A)·x + β·y), ger (A += α·x·yᵀ), symv/hemv, trmv, trsv.
# A is column-major, so a column A[:,j] is a contiguous segment. Dense unit-stride operands that all
# share one element type take SIMD kernels: real (Float32/Float64), complex, and pair types such as a
# one-partial `ForwardDiff.Dual` (`_pairT`), the last two through the kernels tagged with `_palg`.
# gemv-N has its own row-block and column-panel kernels; ger, trmv and trsv are built on the Level-1
# column kernels (`_axpy_simd!`, `_dot_simd` and their pair forms) plus fused panel kernels.
# Everything else (any other `T <: Number`, mixed element types, strided operands) takes a generic
# scalar loop, which is what AD traces, except that a gemv over BLAS floats with strided x or y packs
# the vectors and runs the unit-stride kernels (`_gemv_packed!`).
#
# Shortcut tests on α, β and vector entries use `_exactzero`/`_exactone` (core.jl), never `iszero`/
# `isone`: a dual number with value 0 and a nonzero partial must not be skipped.

# y .*= β, with β==0 → 0 (overwrite, ignoring NaN/Inf per BLAS) and β==1 → no-op.
@inline function _scale_y!(n::Int, β::Number, y, incy::Integer)
    if _exactzero(β)
        iy = _start(n, incy)
        @inbounds for _ in 1:n
            _st!(y, iy, zero(_et(y))); iy += incy
        end
    elseif !_exactone(β)
        _scal!(n, β, y, incy)
    end
    return
end

# SIMD eligibility: A, x, y all the SAME real (Float32/Float64) eltype, A dense with unit column
# stride, x/y dense unit-stride. Checking x/y eltypes (not just A's) is essential — gemv(real A,
# Dual x) from AD must take the generic path, not the SIMD one (which would MethodError on Dual).
@inline function _l2_simd_ok(A, x, y, incx::Integer, incy::Integer)
    T = eltype(A)
    return incx == 1 && incy == 1 && T <: BlasReal && eltype(x) === T && eltype(y) === T &&
        _strided1(A) &&
        _dense1(x) && _dense1(y)
end
# Complex analog: unit-stride, contiguous, matching complex eltypes → the complex-SIMD L2 kernels apply.
@inline function _l2c_simd_ok(A, x, y, incx::Integer, incy::Integer)
    T = eltype(A)
    return incx == 1 && incy == 1 && T <: BlasComplex && eltype(x) === T && eltype(y) === T &&
        _strided1(A) &&
        _dense1(x) && _dense1(y)
end

# gemv-N row-block height in vectors (mr = _GEMV_MR·W rows). MR=8 keeps 8 accumulators feeding both FMA
# units to cover the ~5-cyc latency; MR=4 half-fills the pipe at cache-resident mid-n. Double-pumped Zen4
# occupies each 512-bit pipe TWICE, self-hiding the latency → MR=4 suffices. AVX2 (Zen3) and NATIVE-512
# (Zen5) re-expose it → MR=8 (Zen5 gemvN@256 was 0.86 at MR=4). Keyed on _double_pumped (silicon fact).
# NOT derivable: Zen4 wants 4 while Zen3 and Zen5-mobile want 8, and after the 2026-09-09
# datapath fix NO detected const separates them (Zen4 and Zen5-mobile are BOTH double-pumped, same L2,
# same L3, same nvreg; only L1 32 vs 48 KiB and the family differ, and fitting a rule to that is a
# two-point curve fit). Calibrated by `bench/calibrate.jl`; default 8 until a host pins otherwise.
#
# WHY THE PREDICATE DIED. It was `_double_pumped ? 4 : 8`, justified by "Zen5 gemvN@256 was 0.86 at
# MR=4" — but that measurement was taken on Zen5, which reads FP256 and is therefore
# double-pumped, so the predicate handed the very box that measured MR=4 as WORSE exactly MR=4.
#
# FLEET TABLE (gate-exact regime, GB/s, freq-locked):
#   Zen4  MR=4 -> MR=8:  n=50 92.6->72.4 (-21.8%)  n=100 78.3->60.7 (-22.5%, a red cell)
#                                   n=256 83.6->85.8 (+2.6%)  n=1000 62.3->58.0 (-7.0%)
#   Zen5-mobile: MR=4 measured 0.86 at gemvN@256, i.e. wants 8
#   Zen3: wants 8 (AVX2 re-exposes FMA latency; 8 accumulators cover it)
# So 8 is right on two of three boxes and Zen4's 4 is recoverable by calibration — which is the whole
# contract of the Measure tier, and the only form that is also correct on silicon nobody has benchmarked.
# PDM: Measured — the panel path's height; the row-block path's height comes from `_gemvn_rowblock_mr`. | tune: 0.3 s
const _GEMV_MR_PREF = @load_preference("gemv_mr", nothing)
const _GEMV_MR = something(_GEMV_MR_PREF, 8)::Int

# ── ROW-BLOCK HEIGHT: DERIVED FROM THE CALL, NOT FROM THE µARCH ─────────────────────────────────────
# The row-block driver blocks m rows `mr = MR*W` at a time:
#     while i0 + mr <= m ... end;  mre = m - i0  -> masked remainder
# so the cost of a given MR is set by TWO facts about the CALL, both known at run time:
#   1. `MR*W > m` is DEGENERATE — the loop never executes, the whole call falls into the masked
#      branch, and (mr-m)/mr of every lane is wasted. At W=8 that is every m < 64 under MR=8.
#   2. otherwise the cost is the lanes the driver actually issues — the full blocks plus a masked tail
#      of `nv = cld(m mod h, W)` vectors when `nv ≤ 3`, else of MR vectors (the tail kernel's dispatch)
#      — times a LATENCY factor `max(1, MRsat/MR)`. A block's n-long fma chains are its MR accumulators;
#      MRsat is the count that covers fma latency, `_ILP_TARGET ÷ 2` datapath-wide fmas in flight
#      expressed in register-wide ops: `(_ILP_TARGET ÷ 2) · datapath ÷ SIMD bytes`, 4 where 512-bit
#      registers run on a 256-bit datapath (Zen4, Zen5-mobile), 8 on Zen3.
#   3. EXCEPT when A spills L1 and n is at most the panel width (rule (c) of `_gemvn_rowblock_route`):
#      there the waste `(h - m mod h) mod h` decides, as before. Short chains overlap the next block's
#      in the out-of-order window, so the latency factor overstates MR=2's cost, and Zen5-mobile and
#      Zen3 both measure MR=2 fastest at some of these shapes (e.g. Zen5-mobile 2880x16: MR=2 1.00,
#      MR=8 1.22; Zen3 1424x24: 1.00 vs 1.11).
# Ties prefer the LARGER height.
#
# ⚠ `m mod h` and the bare waste both fail where the latency factor matters: the waste law picks MR=2
# at m = 553, 560, 1032, 1420, 1424, 4104, where a 16-row height wastes least, and at n ≥ 100 MR=2 measures 5-15% behind MR=4 on Zen4 and 4-14% behind MR=8 on
# Zen3; in L1-resident A the stranded-rows law picks MR=2 at m=200 on Zen3, 1.5-1.8x MR=8's time.
#
# FLEET TABLE — the (m, n) shapes this path actually receives at the gate, which is what it is
# validated against: the square `gemvN` cells, where m == n, and the rectangular cells, where m is
# fixed at 505 and n sweeps. Medians of 9 rounds with the arm order rotated, in-process A/B of the
# shipped kernel at each `Val(MR)`; round-to-round spread 0.1-0.6% on the AVX-512 boxes.
#
# The table was taken when the route was a cut at n <= 448 (W=8) or 64 (W=4), which is why AVX2 has
# only two rows. `_gemvn_rowblock_route` now bounds the domain: this function sees L1-resident A,
# single-block columns, n at most the panel width, and line-aligned columns up to `_gemvn_rb()`.
#
#   (m, n)      op(A)     regime     law   Zen4     Zen5     Zen3
#   (50, 50)     19 KiB   in L1       6    6 ✓      6 ✓      6 ✓
#   (64, 64)     32 KiB   in L1       8    8 ✓      8 ✓      8 ✓
#   (100, 100)   78 KiB   spilled     6    2 ✗      6 ✓      panel
#   (128, 128)  128 KiB   spilled     8    8 ✓      8 ✓      panel
#   (256, 256)  512 KiB   spilled     8    8 ✓      8 ✓      panel
#   (505, 131)  516 KiB   spilled     8    8 ✓      4 ✗      panel
#   (505, 256) 1010 KiB   spilled     8    8 ✓      8 ✓      panel
#   (505, 384) 1515 KiB   spilled     8    8 ✓      8 ✓      panel
#   (505, 448) 1767 KiB   spilled     8    8 ✓      8 ✓      panel
# (The law column is this function's answer; the ✓/✗ columns were measured under the earlier
# stranded-rows/waste law, which agreed everywhere except (100, 100), where it picked 2.)
#
# MEASURED, MR forced through `_gemv_n_rowblock!` at each height, row-block time at the chosen MR over
# the best MR, geo-mean (m 100..2880, n 8..448; `bench/probes/gemvn_mr_probe.jl`):
#            waste law    this law     shapes
#   Zen4       1.061        1.012      70
#   Zen3       1.040        1.016      59
#   Zen5m      1.057        1.069      53   (1.039 -> 1.015 over the 16 with n ≥ 128)
# ⚠ Zen5-mobile at n = 25-64 and m ≥ 560 is NOT captured: MR=2 beats every taller height there by
# 12-28% (1424x64: MR=2 1.00, MR=8 1.26) where Zen4 is level within 6% on the same shapes, and nothing
# detected separates the two parts. At m=100, n ≥ 100 Zen4 wants MR=2 and this law picks 6 (5-6%).
#
# The PANEL path is deliberately NOT covered: there the winner does not track the
# waste (measured: Zen3 wants 8 almost everywhere, Zen4 and Zen5 disagree size by size) and the whole
# spread is 0.90-1.19 because the kernel is bandwidth-bound. It keeps `_GEMV_MR`.
@inline _gemvn_mr_latency() = (_ILP_TARGET ÷ 2) * _datapath_bytes(_HW) ÷ _SIMD_BYTES
# Row-block heights `_gemv_n_rowblock!` is compiled for; `_gemvn_rowblock_mr` picks one per call.
# PDM: Literal — the MR values the row-block driver dispatches to, not a tuning value
const _GEMVN_ROWBLOCK_MRS = (2, 4, 6, 8)   # req8-ok: compiled kernel candidate set
@inline function _gemvn_rowblock_mr(m::Int, n::Int, W::Int, ::Type{T}) where {T}
    short = m * n * sizeof(T) > _L1_BYTES && n <= (_gemvn_minner() ? 2 * _GEMVN_NP_WIDE : _GEMV_NP)
    mrsat = _gemvn_mr_latency()
    best = 2
    bestcost = typemax(Int)
    for mr in _GEMVN_ROWBLOCK_MRS   # ascending + `<=` below ⇒ ties resolve to the LARGER height
        h = mr * W
        h > m && continue           # degenerate: no full block would run at all
        r = m % h
        nv = cld(r, W)
        lanes = (m - r) + W * (nv <= 3 ? nv : mr)        # what `_gemv_n_rowblock!` issues
        cost = short ? (h - r) % h :                     # waste
            lanes * max(mrsat, mr) * (lcm(_GEMVN_ROWBLOCK_MRS...) ÷ mr)   # exact lanes·max(1, MRsat/MR)
        if cost <= bestcost
            bestcost = cost
            best = mr
        end
    end
    return best                     # m < 2W: nothing qualifies, and the nv<=3 masked branches own it
end

# PDM: Literal — gemv-N panel width; the comment already reasons in MR and register pressure.
const _GEMV_NP = 8             # gemv-N column-panel width
# ── gemvN m-inner panel (OpenBLAS dgemv_n shape; see _gemv_n_paneldrv_minner!). The old panel path holds
# a full row-block's y in registers and sweeps columns inner, so each of NP=8 A-columns is read in mr-row
# bursts with big gaps → the HW prefetcher can't sustain 8 strided streams (dips at first L3-resident size:
# Zen3 512 0.92, Zen5 2048 0.91). OB inverts it: m-block small enough that the y-block stays L1-resident,
# columns grouped per panel, inner loop streams m DOWN each column (tight, continuous per-column streams
# the prefetchers lock onto), x broadcasts hoisted, y RMW'd from L1. HELPS on AVX2 (narrow → the extra
# per-column streams win) and on double-pumped-512 Zen4 (each 512-bit pipe is occupied twice, hiding the
# y-restream cost); REGRESSES on NATIVE-512 Zen5 (single-pumped ports already saturate, so the y-restream
# is pure overhead — full-sweep worst n=1024 0.91→0.85, both geomean AND worst below the old NP=8 path).
# So gate on the DATAPATH, not a flat default: minner ON iff the vector unit is AVX2 (W<8) OR double-pumped,
# OFF on native-512 (physical criterion over detected consts — CLAUDE.md req#7/#8; validated full-sweep on
# the fleet: Zen3/Zen4 keep the gains, Zen5 reverts to the old path). Panel-width regimes below apply where on.
# PDM: Derived — `_at_gemvn_minner(hw) = _datapath_bytes(hw) < 64`; the µarch split IS the datapath. | tune: n/a — derived, no host measurement needed
const _GEMVN_MINNER_PREF = @load_preference("gemvn_minner", nothing)
# ⚠ THE DEFAULT IS A DATAPATH-GATED BOOLEAN, which the PDM ladder names as a violation in the same
# breath as `_double_pumped(_HW) ? 8 : 4` — a Measure-tier knob that has not been converted yet.
# It is kept for now because converting it needs a fleet A/B that has never been run under valid
# conditions: the Zen5 negative above (m-inner regressed there, worst n=1024 0.91 -> 0.85) was
# measured BEFORE that box was found running with its frequency lock dropped — 4841 MHz against a
# 2000 MHz base — so it is exactly the class of Zen5 result this session had to retract elsewhere.
# `PUREBLAS_FORCE_gemvn_minner=1` (or 0) reaches the REAL entry path so the A/B can be redone on a
# verified-locked box. Resolved ONCE PER PROCESS, never per call (an ENV read in a BLAS-2 hot path
# is itself a regression), and `@static`-gated on the pin so a pinned/trim build compiles the
# resolver out entirely and the all-paths @noalloc proof never sees a OncePerProcess.
@static if isnothing(_GEMVN_MINNER_PREF)
    # Ref, not OncePerProcess (2026-08-19): this caches ONE env read and benchmarks nothing, so the
    # once-object bought a lock-guarded call where a load suffices — and it kept a resolver inside the
    # all-paths @noalloc proof. SEEDED with the no-env value, so the accessor is correct even before
    # `__init__` runs; the once-object could not be, it would have run the resolver. The env read lives
    # in `_init_force_knobs!` at the end of this file.
    # NOW A DERIVATION, not an unconverted Measure knob. `_vwidth(Float64) < 8 || _double_pumped(_HW)`
    # is, on every part in existence, exactly `_datapath_bytes(hw) < 64` — Zen3 is natively 32 B, Zen4
    # double-pumps 512-bit ops over a 256-bit path so it is ALSO 32 B, and only a native-512 part is
    # 64 B. Spelling it as the datapath says WHY rather than enumerating which boxes.
    #
    # MECHANISM, and it is already stated a few lines above for the panel path: m-inner holds a full
    # row-block's y in registers and sweeps columns inner, so it needs ~NP concurrent STRIDED A-streams
    # and the hardware prefetcher cannot sustain them. On a 32 B datapath the FMA units are the
    # bottleneck, so trading load efficiency for register reuse pays; double the datapath and the loads
    # become the bottleneck, so the same trade stops paying. Datapath width IS the criterion.
    #
    # FLEET TABLE — all three boxes freq-locked and VERIFIED before and after, quiet (the contention
    # guard refused and was re-run), gemvN, PB median µs, ratio minner=0 / minner=1:
    #   Zen3      m-inner WINS  gate 0.925 vs 0.901          -> datapath 32 -> true   (shipped)
    #   Zen4 m-inner WINS  gate 0.969 vs 0.953          -> datapath 32 -> true   (shipped)
    #   Zen5 m-inner LOSES n=512 0.916, n=1024 0.964,
    #                    wins n=2048 1.043, flat elsewhere         -> datapath 64 -> false  (shipped)
    #
    # THE ZEN5 NEGATIVE IS NOW VALID. It previously rested on a run taken at 4841 MHz against a
    # 2000 MHz base — the lock had silently dropped — which is why this knob was left unconverted and
    # flagged as a PDM violation. Re-measured on a verified-locked, quiet box the conclusion HOLDS: the
    # old number was right for the wrong reasons. Note the Zen5 response is NON-MONOTONIC (loses at
    # 512/1024, wins at 2048); `false` is right on balance because it avoids an 8.4% and a 3.6% loss at
    # the cost of a 4.3% win, and no single boolean can capture that shape.
    const _GEMVN_MINNER_REF = Ref{Bool}(_at_gemvn_minner(_HW))
    @inline _gemvn_minner() = _GEMVN_MINNER_REF[]
else
    @inline _gemvn_minner() = _GEMVN_MINNER_PREF::Bool
end
# PDM: Literal — row-unroll paired with the gemvn_minner knob; moves with it, not independently.
const _GEMVN_MINNER_U = 4    # row-vector unroll (U·W rows/step): independent y-accumulators to cover FMA latency (ILP)
# Panel width (columns/panel = concurrent A-read streams; y re-streamed n/NP times) — three regimes:
#  narrow  A ≤ 2·L2 (partially L2-resident band, e.g. f64 n=512 = 2 MB): few streams win. NP8 = 0.95 vs OB,
#          NP5/6 ≈ 1.00 (16-round gate check; 5 vs 6 within noise). Mechanism: with A partly L2-resident the
#          L2→L1 feed, not MLP, limits — more concurrent streams only thrash the DL1/its prefetcher.
#          Empirical width: assoc−2 (streams + y + slack fit the 8-way L1); Preferences-overridable.
#  aliased lda·sizeof ≡ 0 mod L1-way (po2 lda: 1024/1536/2048 f64): ALL NP streams index the SAME L1 set,
#          so NP is capped at the associativity (8-way: NP12 1.027/1.264 vs NP8 1.067/1.283 @1024/2048).
#          Proof it's aliasing, not size: de-aliased via lda+8 pad @1024, NP12 1.107 > NP8 1.079 flips back.
#  wide    otherwise: NP12 — fewer y-RMW re-streams; the extra streams cost nothing (streams spread over
#          ≥2 sets: worst case s=way/2 → 12/2+1 = 7 ≤ 8 ways). n=768: NP8 0.978 → NP12 1.019 (A-only read
#          runs 69-71 GB/s vs OB's 67 total, so the y-restream tax was the whole gap). Register-capped:
#          NP+U+1 live vectors = 17 ≤ 32 on AVX-512; on 16-reg ISAs 12+4+1 spills → cap at assoc (=8, the
#          fleet-verified AVX2 config).
# PDM: Derived — formula over detected consts: `max(2, _L1D_ASSOC - 2`
const _GEMVN_NP_NARROW = @load_preference("gemvn_np_narrow", max(2, _L1D_ASSOC - 2))::Int
# PDM: Derived — formula over detected consts: register-capped `min(12, _NVREG - U - 1)` on a 32-register ISA, associativity-capped `_L1D_ASSOC` on 16 (the "wide" regime above)
const _GEMVN_NP_WIDE = @load_preference(
    "gemvn_np_wide",
    _NVREG >= 32 ? min(12, _NVREG - _GEMVN_MINNER_U - 1) : _L1D_ASSOC
)::Int
@inline function _gemvn_minner_np(m::Int, n::Int, lda::Int, ::Type{T}) where {T}
    m * n * sizeof(T) <= 2 * _L2_BYTES && return _GEMVN_NP_NARROW
    (lda * sizeof(T)) % _L1_WAY_BYTES == 0 && return min(_L1D_ASSOC, _GEMVN_NP_WIDE)
    return _GEMVN_NP_WIDE
end
# PDM: Derived — formula over detected consts: `max(_vwidth(Float64), _L1_BYTES ÷ 2 ÷ sizeof(Float64`
const _GEMVN_MB = @load_preference("gemvn_mb", max(_vwidth(Float64), _L1_BYTES ÷ 2 ÷ sizeof(Float64)))::Int  # m-block: y-block ≤ ½L1 stays resident while sweeping all n columns
# minner helps the mid-n/L3 regime (measured Zen4 PB-self: n=512-2048 ~8-10% faster) but the y-restream
# regresses deep-DRAM n (4096 ~16% slower, where the old NP=8 path already gates 1.31×). So cap minner to
# A ≲ a few × L3 and fall back to the old panel path beyond. Crossover is unmeasured on locked HW → tune.
# PDM: Derived — formula over detected consts: `4 * _L3_BYTES`
const _GEMVN_MINNER_MAXA = @load_preference("gemvn_minner_maxa", 4 * _L3_BYTES)::Int  # max A bytes (m·n·sizeof) for minner
# ── ROW-BLOCK OR COLUMN PANEL: THE ROUTE ────────────────────────────────────────────────────────────
# The row-block driver holds one block of y in registers and visits all n columns per block, reading a
# `h·sz`-byte chunk of each column and jumping `lda·sz` to the next. The panel drivers stream each column
# contiguously and re-stream y once per panel. `_gemvn_rowblock_route` picks between them from the
# UNDIVIDED call (`mroute`, `n`, `lda`), so a row-band worker takes the same route as the whole problem
# (req#11). The routes also agree bitwise — each `y[i]` is the same fma chain over j in both — and
# `test/level2_tests.jl` checks that.
#
# The row-block route is taken when any of these holds:
#   (a) A is L1-resident, `m·n·sz ≤ _L1_BYTES`: nothing streams, and keeping y in registers beats any
#       y re-stream.
#   (b) one row block spans the column, `m ≤ _GEMVN_ONEBLOCK·W`: the "chunks" are whole columns, so
#       the row-block reads A as one contiguous stream with no y traffic.
#   (c) `n` is at most the panel route's own width — `2·_GEMVN_NP_WIDE` for m-inner, whose column
#       remainder runs as single-column panels that each re-stream y, and `_GEMV_NP` for the old panel
#       driver, which below one panel IS a row-block that keeps y in memory instead of registers — and
#       the stride is not a multiple of the L1 way (Zen3 1024/2048/4096 at n=16: row-block 1.07-1.20x
#       the panel's time; Zen4 keeps the row-block there through (d)).
#   (d) every column starts on a cache line — the base address AND the stride — up to `_gemvn_rb()`
#       columns, or a quarter of that when the column stride is a multiple of the L1 way.
#
# (d)'S ALIGNMENT TEST IS WHAT THE OLD n-ONLY CUT COULD NOT SEE. When a column does not start on a
# line, every row-block chunk straddles one extra line that the next row block re-reads, and its vector
# loads split, while the panel streams through the same misalignment. Row-block / panel time on Zen4 at
# n=200: lda=553 1.39, lda=560 0.97; lda=769 1.06, lda=768 0.87. The base matters as much as the
# stride: a view starting at row 2 of a line-aligned matrix has every column one element off. The base
# is the UNDIVIDED call's (`abase`), because a row band's own pointer moves by a multiple of W elements,
# which is not a multiple of the line where W·sz < `_CACHELINE`.
# A column stride that is a multiple of the L1 way puts every chunk of a pass in the same sets (the
# predicate `_gemvn_minner_np` already uses), and the crossover drops: on Zen4 the row-block wins to
# n≈100-200 at lda=1024/2048/4096 — the run-to-run spread of power-of-two strides, which move with
# page placement — against n≈384-448 at lda=1032/2056/4104. The quarter takes the low end.
#
# The cap `_GEMVN_RB` on (d) is the plain n cut of the earlier route; deriving it from detected
# constants is an open item.
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 64 : 448`
const _GEMVN_RB = @load_preference("gemvn_rb", _vwidth(Float64) == 4 ? 64 : 448)::Int  # gemv-N: n ≤ this → row-block; larger → column-panel. AVX2 cut dropped 192→64: with _GEMV_MR=8 the sequential-streaming panel path now beats strided row-block for all n≥96 (128: 0.92→1.0); row-block only wins at n≤64 where panel's m<mr all-masked tail dominates. Zen4 1MB L2 → 448.
@inline function _gemvn_rowblock_route(m::Int, n::Int, lda::Int, abase::UInt, ::Type{T}) where {T}
    f = _FKR_gemvn_rb[]
    f >= 0 && return n <= f                      # forced: the plain n cut, for A/B probes
    sz = sizeof(T)
    m * n * sz <= _L1_BYTES && return true                                   # (a)
    m <= _GEMVN_ONEBLOCK * _vwidth(T) && return true                         # (b)
    aliased = (lda * sz) % _L1_WAY_BYTES == 0
    !aliased && n <= (_gemvn_minner() ? 2 * _GEMVN_NP_WIDE : _GEMV_NP) && return true   # (c)
    # (d): every column start `abase + j·lda·sz` on a line, i.e. the base AND the stride
    (abase % _CACHELINE == 0 && (lda * sz) % _CACHELINE == 0) || return false
    return n <= (aliased ? _gemvn_rb() ÷ 4 : _gemvn_rb())
end
# Forceable accessors (the `_ger_np` shape: one const-resolved Ref load, folding to the const when
# unforced — not a keyed lookup, so GKH-clean). Added 2026-08-27 to make the Zen5 COLD BAND testable:
# with a fresh operand per sample (the gate regime) PB/OB is 0.84-0.94 CONTINUOUSLY over n=768-1280
# while OpenBLAS's cold bandwidth is flat there, and n=1024 passing at 1.02 is the one size the po2
# ladder happened to sample. These two knobs shape that regime and could not be A/B'd as load-time
# consts. See kb `pureblas-zen5-gemvn-cold-band`.
@inline _gemvn_rb() = (f = _FKR_gemvn_rb[]; f >= 0 ? f : _GEMVN_RB)
@inline _gemvn_mb() = (f = _FKR_gemvn_mb[]; f >= 0 ? f : _GEMVN_MB)
#                                unmasked full-block kernel, dominates per-column at every n ≥ 512,
#                                incl. the n=512 power-of-2 / just-over-L2 case → 0.96×).
# gemv-N (column-major A makes it transpose-like — see kb finding): two regimes —
#   small n: row-block (y in registers across all cols; A strided but cache-resident),
#   else:    column-panel (accumulate _GEMV_NP cols/pass → y re-streamed n/_GEMV_NP times, A in
#            _GEMV_NP sequential streams; an unmasked full-block kernel makes it dominate per-column
#            at every n ≥ 512, incl. the huge-n y-restream that the per-column path lost at n=4096).

# Row-block: full block (β folded) + masked remainder for any m.
@generated function _gemv_n_block!(
        yb::Ptr{T}, Ab::Ptr{T}, lda::Int, xp::Ptr{T}, n::Int,
        α::T, β::T, ::Val{MR}, ::Val{B0}
    ) where {T, MR, B0}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    body = quote end
    if B0
        for v in 1:MR
            push!(body.args, :($(Symbol(:c, v)) = zero($V)))
        end
    else
        push!(body.args, :(bv = $V(β)))
        for v in 1:MR
            push!(body.args, :($(Symbol(:c, v)) = bv * vload($V, yb + $((v - 1) * W * sz))))
        end
    end
    push!(body.args, :(av = $V(α)))
    inner = quote end
    push!(inner.args, :(xj = av * $V(unsafe_load(xp, j + 1))))
    for v in 1:MR
        push!(inner.args, :($(Symbol(:c, v)) = muladd(vload($V, Ab + ($((v - 1) * W) + j * lda) * $sz), xj, $(Symbol(:c, v)))))
    end
    push!(
        body.args, :(
            for j in 0:(n - 1)
                $inner
            end
        )
    )
    for v in 1:MR
        push!(body.args, :(vstore($(Symbol(:c, v)), yb + $((v - 1) * W * sz))))
    end
    push!(body.args, :(return nothing))
    return body
end

@generated function _gemv_n_block_masked!(
        yb::Ptr{T}, Ab::Ptr{T}, lda::Int, xp::Ptr{T}, n::Int,
        α::T, β::T, mrows::Int, ::Val{NV}, ::Val{B0}
    ) where {T, NV, B0}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    body = quote end
    lanetuple = Expr(:tuple, (0:(W - 1))...)
    push!(body.args, :(lanes = Vec{$W, Int}($lanetuple)))
    for v in 1:NV
        push!(body.args, :($(Symbol(:k, v)) = (lanes + $((v - 1) * W)) < mrows))
    end
    if B0
        for v in 1:NV
            push!(body.args, :($(Symbol(:c, v)) = zero($V)))
        end
    else
        push!(body.args, :(bv = $V(β)))
        for v in 1:NV
            push!(body.args, :($(Symbol(:c, v)) = bv * vload($V, yb + $((v - 1) * W * sz), $(Symbol(:k, v)))))
        end
    end
    push!(body.args, :(av = $V(α)))
    inner = quote end
    push!(inner.args, :(xj = av * $V(unsafe_load(xp, j + 1))))
    for v in 1:NV
        push!(inner.args, :($(Symbol(:c, v)) = muladd(vload($V, Ab + ($((v - 1) * W) + j * lda) * $sz, $(Symbol(:k, v))), xj, $(Symbol(:c, v)))))
    end
    push!(
        body.args, :(
            for j in 0:(n - 1)
                $inner
            end
        )
    )
    for v in 1:NV
        push!(body.args, :(vstore($(Symbol(:c, v)), yb + $((v - 1) * W * sz), $(Symbol(:k, v)))))
    end
    push!(body.args, :(return nothing))
    return body
end

# One row block for the whole column: NV vectors, only the last one masked (`mrows` rows in all), so
# A is read once, as one contiguous stream when `lda == m`, and no row waits in a remainder block whose
# single accumulator is one fma chain n long. `y[i]` is the same fma chain over j as in the other
# row-block kernels.
#
# MEASURED, Zen4, time of the 8-vector row blocks (and the panel route where rule (b) of
# `_gemvn_rowblock_route` does not hold without this kernel) over this kernel, same bits, fresh
# operands per sample:
#   Float64  m x n   65x65  72x72  100x100  104x104  127x127  128x128  100x1000  100x4096  128x1000
#                    1.28   1.07   1.12     1.08     1.19     1.00     1.11      1.27      1.03
#   Float32  130x130 1.34, 200x200 1.17, 256x256 1.00, 200x1000 1.16
# With every vector masked instead (`_gemv_n_block_masked!`) a column costs two instructions per
# vector, and the gain at 100x40 is lost.
@generated function _gemv_n_block_tail!(
        yb::Ptr{T}, Ab::Ptr{T}, lda::Int, xp::Ptr{T}, n::Int,
        α::T, β::T, mrows::Int, ::Val{NV}, ::Val{B0}
    ) where {T, NV, B0}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    c = [Symbol(:c, v) for v in 1:NV]
    off(v) = (v - 1) * W * sz
    ld(p, v) = v == NV ? :(vload($V, $p + $(off(v)), k)) : :(vload($V, $p + $(off(v))))
    return quote
        k = (Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...))) + $((NV - 1) * W)) < mrows
        $(B0 ? :(nothing) : :(bv = $V(β)))
        $((B0 ? :($(c[v]) = zero($V)) : :($(c[v]) = bv * $(ld(:yb, v))) for v in 1:NV)...)
        av = $V(α)
        for j in 0:(n - 1)
            xj = av * $V(unsafe_load(xp, j + 1)); pj = Ab + j * lda * $sz
            $((:($(c[v]) = muladd($(ld(:pj, v)), xj, $(c[v]))) for v in 1:NV)...)
        end
        $((v == NV ? :(vstore($(c[v]), yb + $(off(v)), k)) : :(vstore($(c[v]), yb + $(off(v)))) for v in 1:NV)...)
        return nothing
    end
end

# The tallest single block: one accumulator per vector of the column. Half of the register file, which
# is the range measured on AVX-512 (9 to 16 vectors); with 16 registers it equals the tallest height of
# `_GEMVN_ROWBLOCK_MRS` and `_gemv_n_oneblock!` is never called. Every host with 32 vector registers
# takes this kernel; it is measured on Zen4 only.
# PDM: Derived — formula over `_NVREG`
const _GEMVN_ONEBLOCK = clamp(_NVREG ÷ 2, last(_GEMVN_ROWBLOCK_MRS), 16)   # 16: the last arm below
@inline function _gemv_n_oneblock!(m::Int, n::Int, α::T, A, x, y, β::T, b0::Val) where {T <: BlasReal}
    nv = cld(m, _vwidth(T))                                   # 9 to 16
    GC.@preserve A x y begin
        ap = pointer(A); lda = stride(A, 2); xp = _ptr(x); yp = _ptr(y)
        # Each arm is the value of `nv` as a type: the number of vectors of this column, not a tuned one.
        if nv <= 9
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(9), b0)    # req8-ok: nv as a type
        elseif nv == 10
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(10), b0)   # req8-ok: nv as a type
        elseif nv == 11
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(11), b0)   # req8-ok: nv as a type
        elseif nv == 12
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(12), b0)   # req8-ok: nv as a type
        elseif nv == 13
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(13), b0)   # req8-ok: nv as a type
        elseif nv == 14
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(14), b0)   # req8-ok: nv as a type
        elseif nv == 15
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(15), b0)   # req8-ok: nv as a type
        else
            _gemv_n_block_tail!(yp, ap, lda, xp, n, α, β, m, Val(16), b0)   # req8-ok: nv as a type
        end
    end
    return y
end

# `MR` is a PARAMETER for the same reason `_gemv_n_paneldrv!` takes one: so a calibrator or probe can
# A/B the row-block height against the REAL driver in ONE process. It matters MORE here than there,
# because `_gemv_n_simd!` sends every shape `_gemvn_rowblock_route` accepts down THIS path — so a harness
# that arms only the panel driver is measuring a path production does not take at small n. That is
# exactly what `bench/calibrate.jl`'s first `calibrate_gemv_mr` did at n=100.
@inline function _gemv_n_rowblock!(
        m::Int, n::Int, α::T, A, x, y, β::T, ::Val{B0},
        ::Val{MR} = Val(_GEMV_MR)
    ) where {T <: BlasReal, B0, MR}
    W = _vwidth(T); mr = MR * W
    GC.@preserve A x y begin
        Aptr = pointer(A); yptr = _ptr(y); xptr = _ptr(x); lda = stride(A, 2); sz = sizeof(T)
        i0 = 0
        while i0 + mr <= m
            _gemv_n_block!(yptr + i0 * sz, Aptr + i0 * sz, lda, xptr, n, α, β, Val(MR), Val(B0))
            i0 += mr
        end
        mre = m - i0
        if mre > 0
            yb = yptr + i0 * sz; Ab = Aptr + i0 * sz; nv = cld(mre, W)
            if nv == 1
                _gemv_n_block_masked!(yb, Ab, lda, xptr, n, α, β, mre, Val(1), Val(B0))
            elseif nv == 2
                _gemv_n_block_masked!(yb, Ab, lda, xptr, n, α, β, mre, Val(2), Val(B0))
            elseif nv == 3
                _gemv_n_block_masked!(yb, Ab, lda, xptr, n, α, β, mre, Val(3), Val(B0))
            else
                _gemv_n_block_masked!(yb, Ab, lda, xptr, n, α, β, mre, Val(MR), Val(B0))
            end
        end
    end
    return y
end

# Column-panel × masked-row-block: accumulate Peff columns of one panel into a y-block, RMW y
# once per (panel, row-block) → y re-streamed n/_GEMV_NP times, A read as _GEMV_NP sequential
# streams. y pre-scaled by β by the driver.
@generated function _gemv_n_panel!(
        yb::Ptr{T}, Ab::Ptr{T}, lda::Int, xp::Ptr{T}, jc::Int, Peff::Int,
        mrows::Int, α::T, ::Val{NV}
    ) where {T, NV}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    body = quote end
    lanetuple = Expr(:tuple, (0:(W - 1))...)
    push!(body.args, :(lanes = Vec{$W, Int}($lanetuple)))
    for v in 1:NV
        push!(body.args, :($(Symbol(:k, v)) = (lanes + $((v - 1) * W)) < mrows))
    end
    push!(body.args, :(av = $V(α)))
    for v in 1:NV
        push!(body.args, :($(Symbol(:c, v)) = vload($V, yb + $((v - 1) * W * sz), $(Symbol(:k, v)))))
    end
    inner = quote end
    push!(inner.args, :(xj = av * $V(unsafe_load(xp, jc + cc + 1))))
    for v in 1:NV
        push!(inner.args, :($(Symbol(:c, v)) = muladd(vload($V, Ab + ($((v - 1) * W) + (jc + cc) * lda) * $sz, $(Symbol(:k, v))), xj, $(Symbol(:c, v)))))
    end
    push!(
        body.args, :(
            for cc in 0:(Peff - 1)
                $inner
            end
        )
    )
    for v in 1:NV
        push!(body.args, :(vstore($(Symbol(:c, v)), yb + $((v - 1) * W * sz), $(Symbol(:k, v)))))
    end
    push!(body.args, :(return nothing))
    return body
end

# Unmasked full-row-block variant (mre == mr): the common case — no mask overhead. Needed so the
# panel path is competitive at mid n (e.g. n=512), where the masked version's per-block overhead cost
# ~12% vs per-column.
@generated function _gemv_n_panel_full!(
        yb::Ptr{T}, Ab::Ptr{T}, lda::Int, xp::Ptr{T}, jc::Int,
        Peff::Int, α::T, ::Val{MR}
    ) where {T, MR}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    body = quote end
    push!(body.args, :(av = $V(α)))
    for v in 1:MR
        push!(body.args, :($(Symbol(:c, v)) = vload($V, yb + $((v - 1) * W * sz))))
    end
    inner = quote end
    push!(inner.args, :(xj = av * $V(unsafe_load(xp, jc + cc + 1))))
    for v in 1:MR
        push!(inner.args, :($(Symbol(:c, v)) = muladd(vload($V, Ab + ($((v - 1) * W) + (jc + cc) * lda) * $sz), xj, $(Symbol(:c, v)))))
    end
    push!(
        body.args, :(
            for cc in 0:(Peff - 1)
                $inner
            end
        )
    )
    for v in 1:MR
        push!(body.args, :(vstore($(Symbol(:c, v)), yb + $((v - 1) * W * sz))))
    end
    push!(body.args, :(return nothing))
    return body
end

# `MR` is a PARAMETER, not the const read inline, so `bench/calibrate.jl` can A/B row-block heights in ONE
# process against the REAL driver — the `_ger_np!(…, Val(NP))` shape the ger calibrator already uses.
# Production passes `Val(_GEMV_MR)` from `_gemv_n_simd!`, so the shipped path is unchanged and still
# const-folds. Without this the knob could only be A/B'd by editing the const and comparing ACROSS
# processes, which is the cross-run comparison this project's methodology forbids.
@inline function _gemv_n_paneldrv!(m::Int, n::Int, α::T, A, x, y, β::T, ::Val{B0}, ::Val{MR} = Val(_GEMV_MR)) where {T <: BlasReal, B0, MR}
    W = _vwidth(T); mr = MR * W
    GC.@preserve A x y begin
        Aptr = pointer(A); yptr = _ptr(y); xptr = _ptr(x); lda = stride(A, 2); sz = sizeof(T)
        if B0
            @inbounds for i in 1:m
                unsafe_store!(yptr, zero(T), i)
            end
        elseif β != one(T)
            @inbounds for i in 1:m
                unsafe_store!(yptr, β * unsafe_load(yptr, i), i)
            end
        end
        jc = 0
        while jc < n
            Peff = min(_GEMV_NP, n - jc)
            i0 = 0
            while i0 + mr <= m   # full row-blocks: unmasked (no per-block mask overhead)
                _gemv_n_panel_full!(yptr + i0 * sz, Aptr + i0 * sz, lda, xptr, jc, Peff, α, Val(MR))
                i0 += mr
            end
            mre = m - i0          # masked remainder
            if mre > 0
                yb = yptr + i0 * sz; Ab = Aptr + i0 * sz; nv = cld(mre, W)
                if nv == 1
                    _gemv_n_panel!(yb, Ab, lda, xptr, jc, Peff, mre, α, Val(1))
                elseif nv == 2
                    _gemv_n_panel!(yb, Ab, lda, xptr, jc, Peff, mre, α, Val(2))
                elseif nv == 3
                    _gemv_n_panel!(yb, Ab, lda, xptr, jc, Peff, mre, α, Val(3))
                else
                    _gemv_n_panel!(yb, Ab, lda, xptr, jc, Peff, mre, α, Val(MR))
                end
            end
            jc += _GEMV_NP
        end
    end
    return y
end

# m-inner panel (OB dgemv_n shape): yb[0:mb) += Σ_{c=0}^{NP-1} (α·x[jc+c])·A[:,jc+c], streaming m DOWN
# each column. NP x-broadcasts hoisted; U row-vectors held in registers per step for ILP; masked W-tail.
@generated function _gemv_n_panel_minner!(
        yb::Ptr{T}, Ab::Ptr{T}, lda::Int, xp::Ptr{T},
        jc::Int, mb::Int, α::T, ::Val{NP}, ::Val{U}
    ) where {T, NP, U}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    lanetuple = Expr(:tuple, (0:(W - 1))...)
    body = quote
        av = $V(α)
        lanes = Vec{$W, Int}($lanetuple)
    end
    for c in 1:NP
        push!(body.args, :($(Symbol(:xb, c)) = av * $V(unsafe_load(xp, jc + $c))))
    end   # α·x[jc+c-1]
    main = quote end
    for u in 1:U
        push!(main.args, :($(Symbol(:y, u)) = vload($V, yb + (i + $((u - 1) * W)) * $sz)))
    end
    for c in 1:NP, u in 1:U
        push!(
            main.args, :(
                $(Symbol(:y, u)) = muladd(
                    vload($V, Ab + (i + $((u - 1) * W) + (jc + $(c - 1)) * lda) * $sz), $(Symbol(:xb, c)), $(Symbol(:y, u))
                )
            )
        )
    end
    for u in 1:U
        push!(main.args, :(vstore($(Symbol(:y, u)), yb + (i + $((u - 1) * W)) * $sz)))
    end
    push!(body.args, :(i = 0))
    push!(
        body.args, :(
            while i + $(U * W) <= mb
                $main; i += $(U * W)
            end
        )
    )
    tail = quote
        msk = lanes < (mb - i)
        yt = vload($V, yb + i * $sz, msk)
    end
    for c in 1:NP
        push!(tail.args, :(yt = muladd(vload($V, Ab + (i + (jc + $(c - 1)) * lda) * $sz, msk), $(Symbol(:xb, c)), yt)))
    end
    push!(tail.args, :(vstore(yt, yb + i * $sz, msk)))
    push!(
        body.args, :(
            while i < mb
                $tail; i += $W
            end
        )
    )
    push!(body.args, :(return nothing))
    return body
end

# m-BLOCKED driver: each m-block's y stays ≤½L1 resident while all n columns stream through it once,
# NP columns per panel, m streamed inner (tight per-column streams). β pre-applied per y-block, then
# panels pure-accumulate. This is OpenBLAS's dgemv_n structure (NBMAX m-block × 4-col groups).
# One m-block × all its column panels at compile-time width NP (Val-dispatched by the driver below).
@inline function _gemv_n_mblock_minner!(
        yb::Ptr{T}, Ab0::Ptr{T}, lda::Int, xptr::Ptr{T}, n::Int,
        mb::Int, α::T, ::Val{NP}
    ) where {T, NP}
    jc = 0
    while jc + NP <= n
        _gemv_n_panel_minner!(yb, Ab0, lda, xptr, jc, mb, α, Val(NP), Val(_GEMVN_MINNER_U))
        jc += NP
    end
    while jc < n                                 # column remainder (< NP): 1-column panels
        _gemv_n_panel_minner!(yb, Ab0, lda, xptr, jc, mb, α, Val(1), Val(_GEMVN_MINNER_U))
        jc += 1
    end
    return
end

@inline _gemv_n_paneldrv_minner!(m::Int, n::Int, α::T, A, x, y, β::T, b0::Val{B0}) where {T <: BlasReal, B0} =
    _gemv_n_paneldrv_minner!(m, n, α, A, x, y, β, b0, m)

# `mroute` is the UNDIVIDED row count, and here it is a req#11 REQUIREMENT rather than a tuning
# nicety. `_gemvn_minner_np` returns the PANEL WIDTH — the number of columns that share one pass —
# so it re-chunks the n-chain, and a row-band worker seeing 1/nw of the bytes would pick a different
# width and accumulate each `y[i]` in a different order. Row-band callers pass the whole `m`.
@inline function _gemv_n_paneldrv_minner!(
        m::Int, n::Int, α::T, A, x, y, β::T, ::Val{B0}, mroute::Int
    ) where {T <: BlasReal, B0}
    GC.@preserve A x y begin
        Aptr = pointer(A); yptr = _ptr(y); xptr = _ptr(x); lda = stride(A, 2); sz = sizeof(T)
        np = _gemvn_minner_np(mroute, n, lda, T) # regime-selected panel width (consts → Val below is static)
        i0 = 0
        while i0 < m
            mb = min(_gemvn_mb(), m - i0)
            yb = yptr + i0 * sz; Ab0 = Aptr + i0 * sz
            if B0                                        # β pre-scale this y-block once; panels then accumulate
                @inbounds for i in 1:mb
                    unsafe_store!(yb, zero(T), i)
                end
            elseif β != one(T)
                @inbounds for i in 1:mb
                    unsafe_store!(yb, β * unsafe_load(yb, i), i)
                end
            end
            if np == _GEMVN_NP_WIDE
                _gemv_n_mblock_minner!(yb, Ab0, lda, xptr, n, mb, α, Val(_GEMVN_NP_WIDE))
            elseif np == _GEMVN_NP_NARROW
                _gemv_n_mblock_minner!(yb, Ab0, lda, xptr, n, mb, α, Val(_GEMVN_NP_NARROW))
            else                                         # aliased-lda cap (≤ L1 associativity)
                _gemv_n_mblock_minner!(yb, Ab0, lda, xptr, n, mb, α, Val(min(_L1D_ASSOC, _GEMVN_NP_WIDE)))
            end
            i0 += mb
        end
    end
    return y
end

# THE PUBLIC gemv-N DISPATCHER, and the threading seam. Threading belongs HERE and not one level down
# in `_gemv_n_paneldrv!`, because `_tri_scat!` — the trmv/trsv scatter — calls that driver DIRECTLY to
# dodge the row-block path and the kwarg layer. Four `test/perthread_lint_baseline.txt` entries
# (`_TRSV_RRCP*`, `_TRSV_RCP*`, `_TRMV_ACC*`) are justified by exactly that: "`_tri_scat!` reaches
# `_sme_gemv!` or `_gemv_n_paneldrv!` DIRECTLY, not the public `gemv!`, and neither those kernels nor
# the rest of the trmv-N path forks a task." Putting the pool in the paneldrv would make those
# per-thread owners reachable across a fork and silently invalidate all four. The cost is that
# trmv-N/trsv do NOT inherit gemv-N's threading; that is the trade, and it is deliberate.
#
# `b0` IS A `Bool`, NOT A `Val`. Through the pool's job dispatch, a gemm can reach `_gemv!` and so
# this method again while it is already on the inference stack, and inference then widens the
# repeated call's argument types: a `Val{true}` becomes `Val`, and the call below dispatches at run
# time (the dual `gemm!` strict contract in test/dual_tests.jl catches it). A widened `Bool` is
# still a `Bool`.
@inline function _gemv_n_simd!(m::Int, n::Int, α::T, A, x, y, β::T, b0::Bool) where {T <: BlasReal}
    nw = _gemvn_workers(m, n, T)
    if nw > 1
        GC.@preserve A x y _gemvn_threaded!(
            m, n, α, pointer(A), stride(A, 2), _ptr(x), _ptr(y), β, b0, nw
        )
        return y
    end
    abase = UInt(pointer(A))
    return b0 ? _gemv_n_simd!(m, n, α, A, x, y, β, Val(true), m, abase) :
        _gemv_n_simd!(m, n, α, A, x, y, β, Val(false), m, abase)
end

# `mroute` and `abase` are the UNDIVIDED call's row count and A base address: a row band passes the
# whole problem's, so `_gemvn_rowblock_route` answers the same for every band (req#11). A band's own
# pointer is offset by a multiple of W elements, which is not a multiple of the line on every part.
@inline function _gemv_n_simd!(
        m::Int, n::Int, α::T, A, x, y, β::T, ::Val{B0}, mroute::Int, abase::UInt
    ) where {T <: BlasReal, B0}
    if _gemvn_rowblock_route(mroute, n, stride(A, 2), abase, T)
        # Per-call row-block height, always derived (see `_gemvn_rowblock_mr`). The branch runs once
        # per gemv! call against a driver that then loops over m — not in any inner loop.
        #
        # ⚠ `_GEMV_MR` DOES NOT REACH HERE, AND THAT SEPARATION IS THE POINT. It is the PANEL path's
        # height and stays Measure tier there, because no detected constant separates the boxes for
        # that path. Letting the same preference also select here made one key govern two paths with
        # different winners: a `gemv_mr` pin — which the panel path needs — compiled this derivation
        # out, so on a tuned box the row-block height was whatever the panel wanted, and the law's
        # own correctness went unmeasured on exactly the hosts that decide the gate.
        mr = _gemvn_rowblock_mr(m, n, _vwidth(T), T)
        if last(_GEMVN_ROWBLOCK_MRS) * _vwidth(T) < m <= _GEMVN_ONEBLOCK * _vwidth(T)
            _gemv_n_oneblock!(m, n, α, A, x, y, β, Val(B0))
        elseif mr == 8
            _gemv_n_rowblock!(m, n, α, A, x, y, β, Val(B0), Val(8))
        elseif mr == 6
            _gemv_n_rowblock!(m, n, α, A, x, y, β, Val(B0), Val(6))
        elseif mr == 4
            _gemv_n_rowblock!(m, n, α, A, x, y, β, Val(B0), Val(4))
        else
            _gemv_n_rowblock!(m, n, α, A, x, y, β, Val(B0), Val(2))
        end
        # `mroute`, NOT `m`: this predicate selects between two drivers whose n-chunking differs — minner
        # uses `_gemvn_minner_np` columns per panel, the old path a flat `_GEMV_NP` — so a row band that
        # flipped it would accumulate `y[i]` in a different order. req#11, not tuning.
    elseif _gemvn_minner() && mroute * n * sizeof(T) <= _GEMVN_MINNER_MAXA   # mid-n/L3 regime; large-n DRAM → old path (already gates)
        _gemv_n_paneldrv_minner!(m, n, α, A, x, y, β, Val(B0), mroute)
    else
        _gemv_n_paneldrv!(m, n, α, A, x, y, β, Val(B0))
    end
    return y
end

# gemv-T column-block: NC column-dots accumulated together, reusing each x W-chunk across the NC
# columns (one set of horizontal sums per block) — cuts per-column overhead for small n. β folded
# in; masked tail for the row remainder.
# Build the NC per-column base pointers as a tuple WITHOUT a closure. `ntuple(c -> …, Val(NC))` boxes
# its closure here — 33 KB allocated per gemv call at n=256, one heap allocation per column block, and
# a 28x slowdown on the gate. A @generated tuple expression has no closure to box.
@inline @generated function _colbases(p::Ptr{T}, lda::Int, sz::Int, ::Val{NC}) where {T, NC}
    # ⚠ `Expr(:meta, :inline)` IN THE BODY, not just `@inline` on the signature: @inline does NOT
    # propagate into a @generated function CodeInfo (Julia 1.12). Without it this does not inline, the
    # returned tuple is BOXED, and gemv! allocates ~170 B per column block — 10.8 KB per call at
    # n=256. Same hazard already recorded for the Vec-argument kernels.
    return Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(p + $(c - 1) * lda * sz) for c in 1:NC)...))
end

@noinline @generated function _gemv_t_block!(
        yp::Ptr{T}, ps::NTuple{NC, Ptr{T}}, xp::Ptr{T}, m::Int,
        α::T, β::T, ::Val{NC}, ::Val{B0}, ::Val{U}, ::Val{PFB}, ::Val{HALF}
    ) where {T, NC, B0, U, PFB, HALF}
    # PFB = software-prefetch distance in BYTES ahead of each A column stream; 0 = no prefetch.
    # WHY IT EXISTS (measured, not guessed — see the bandwidth decomposition in `_measure_gemvt_pf`):
    # on Zen5 this loop reads A out of L2 at a FLAT 32 B/cycle at both n=128 and n=256 while AOCL
    # sustains 37-44 B/cy on the same bytes, and out of L1 (n=64) it reaches 44 B/cy and BEATS AOCL.
    # So the deficit is L2->L1 stream supply, not the arithmetic, the epilogue, or the entry path.
    # ⚠ NO DEFAULT ARG on a @generated function — juliac --trim fails on the default-arg trampoline
    # (it lowers to an `invoke ::Any`). Every call site passes Val(U) explicitly.
    # ⚠ M-UNROLL. At U=1 the loop does W rows per iteration: ONE x-load, NC FMAs, then increment and
    # compare — bookkeeping amortized over NC=4 useful instructions. AOCL's dgemv-T does 32 rows per
    # iteration (4 chunks of 8) so its overhead rides on 32 FMAs. That is the structural delta that
    # SURVIVED after the column count was falsified on both boxes (see the NC tables in
    # `_measure_gemvt_nc`): more columns hurt, so the remaining suspect is the row loop.
    # Each (column, chunk) gets its OWN accumulator rather than folding chunks into one, which is where
    # this differs from AOCL: shared accumulators would make each iteration a U-deep dependent chain per
    # column, trading loop overhead for latency. Independent accumulators cost NC·U registers and give
    # NC·U independent chains; the caller's `_gemvt_u_max` keeps that inside `_NVREG`.
    # HALF: vectors of half the register width — see `_gemvt_half` for when the caller asks for it.
    W = HALF ? _vwidth(T) ÷ 2 : _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    # ACCUMULATOR FOLDING, derived — no knob. Independent (column, chunk) accumulators cost NC·U
    # registers and give NC·U independent chains; that is the right trade while it FITS. Past `_NVREG`
    # the spill costs more than the extra chains buy, so fold the U chunks of a column onto ONE
    # accumulator: NC·U registers become NC, the chain depth per column becomes U, and the machine
    # still has NC independent chains to cover FMA latency. This is exactly AOCL's
    # `bli_dgemv_t_zen_int_avx512` shape (8 accumulators, 32 rows per iteration) and it is what makes
    # NC=8 × U=4 register-legal on AVX-512: 8·4+4+2 = 38 > 32 independent, 8+4+2 = 14 folded.
    # U == -1 is the register-preload arm (see below); it is a one-chunk shape, so it never folds.
    fold = U != -1 && NC * U + U + 2 > _NVREG
    acc(c, u) = Symbol(:a, c, :_, fold ? 1 : u)
    body = quote end
    lanetuple = Expr(:tuple, (0:(W - 1))...)
    push!(body.args, :(lanes = Vec{$W, Int}($lanetuple)))
    # ── HOIST ONE INDEPENDENT BASE POINTER PER COLUMN. Writing the address inline as
    # `Ab + (i + (c-1)*lda)*sz` lets LLVM strength-reduce it, and past NC=4 it emits a SERIAL CHAIN:
    #   NC=4   vfmadd231pd zmm4, zmm5, [rsi + 8*r9]   ← four independent bases, 1 add in the loop
    #          vfmadd231pd zmm3, zmm5, [r14 + 8*r9]
    #          vfmadd231pd zmm2, zmm5, [r11 + 8*r9]
    #          vfmadd231pd zmm1, zmm5, [rbx + 8*r9]
    #   NC=8   vfmadd231pd zmm6, zmm9, [r10 + rbx]    ← SEVEN adds, each depending on the last
    #          add rbx, r10
    #          vfmadd231pd zmm5, zmm9, [r10 + rbx]
    #          add rbx, r10                            ... 6 deep
    # Stream k's address then cannot be computed until stream k-1's is, so the loads cannot issue in
    # parallel and the extra columns buy no memory-level parallelism at all. THAT is why every NC=8
    # arm measured identical to NC=4 (kb/findings/pureblas-zen5-gemvt-l2-invariant.md): the arm was
    # crippled, not the hypothesis. `_trmv_fused8!` already hoists c0..c7 by hand for this reason.
    # ⚠ AND HOISTING DOES NOT FIX IT — measured, do not retry. With the bases hoisted as loop-invariant
    # pointers, LLVM loop-strength-reduction REBUILDS the identical 6-deep chain, and wrapping each
    # base in `Base.compilerbarrier(:const, …)` does not stop it either. The cause is x86-64's 16
    # GPRs: eight independent bases plus index, limit, xp, yp and temps do not fit, so LSR trades the
    # registers for the dependency. That is the right call for register pressure and the wrong one for
    # memory-level parallelism, and the preference is not expressible from Julia.
    # WHAT THIS INVALIDATES: every NC >= 8 arm ever measured here. None of them was a test of stream
    # count — the streams existed in the source and not in the machine code, which is exactly why
    # NC=8 could only ever come back "no different from NC=4". NC=4 is chain-free (four independent
    # bases, one `add` in the loop), which is why it ships.
    # The hoist is kept: it is equivalent, it matches `_trmv_fused8!`, and it makes the intent legible
    # next to this note.
    for c in 1:NC
        push!(body.args, :($(Symbol(:pc, c)) = ps[$c]))
    end
    for c in 1:NC, u in 1:((fold || U == -1) ? 1 : U)
        push!(body.args, :($(Symbol(:a, c, :_, u)) = zero($V)))
    end
    full = quote end
    for u in 1:U
        push!(full.args, :($(Symbol(:xc, u)) = vload($V, xp + (i + $((u - 1) * W)) * $sz)))
    end
    # EMISSION ORDER IS ROW-CHUNK-MAJOR (u outer, c inner), and it is not cosmetic when FOLDED.
    # Column-major emission (`for c, u`) puts a column's U dependent FMAs back-to-back with nothing
    # between them — a U-deep chain stalling on FMA latency — and bursts U consecutive lines from one
    # stream before touching the next. Chunk-major interleaves: between two dependent FMAs on the same
    # accumulator sit NC-1 independent ones, and the loads round-robin across the NC streams one line
    # at a time. That is the order AOCL's `bli_dgemv_t_zen_int_avx512` emits. At U=1 the two orders are
    # the same instruction sequence, so the shipped NC=4/U=1 path is untouched by this choice.
    for u in 1:U, c in 1:NC
        push!(
            full.args,
            :(
                $(acc(c, u)) = muladd(
                    vload($V, $(Symbol(:pc, c)) + (i + $((u - 1) * W)) * $sz), $(Symbol(:xc, u)),
                    $(acc(c, u))
                )
            )
        )
    end
    if PFB > 0                       # one prefetch per column per iteration, PFB bytes downstream
        for c in 1:NC
            push!(full.args, :(_prefetch($(Symbol(:pc, c)) + i * $sz + $PFB)))
        end
    end
    if U == -1
        # ── U = -1: REGISTER-PRELOAD ARM (one W-chunk ahead), the last structural difference to AOCL.
        # Every other emission makes the A load a MEMORY OPERAND of the FMA
        # (`vfmadd231pd zmm, zmm, [mem]`), which binds the load to the FP µop: the load cannot retire
        # into a register and run ahead on its own. That would cap achieved memory-level parallelism in
        # a way that is INVARIANT to how many such FMAs are named per loop body — which is exactly the
        # invariance measured on Zen5, where seven levers (NC, U, fold, emission order, per-column,
        # software prefetch, lda padding) all leave the rate at 2.00 cycles/line. See
        # kb/findings/pureblas-zen5-gemvt-l2-invariant.md.
        # ⚠⚠ MEASURED 2026-08-08 ON ZEN5 AND FALSIFIED. The arm stays, forceable, precisely because it
        # is the idea two independent reviews reached for — do not rebuild it, read this:
        #   arm                 cycles    fills     B/cy   cy/line  hwpf%  inst/line
        #   preload    run 1    1.988e9   1.028e9   33.1    1.93    11.2     4.03
        #   mem-operand         2.061e9   1.024e9   31.8    2.01     4.4     2.83
        #   preload    run 2    2.177e9   1.024e9   30.1    2.13     5.9     4.06
        #   AOCL                1.523e9   1.036e9   43.5    1.47    23.6     1.82
        # The two preload runs STRADDLE the memory-operand arm (1.93 and 2.13 against 2.01), so the
        # spread is run-to-run and the emission is not the cause. Binding the load into the FMA does
        # NOT cap the rate. That makes EIGHT independent levers that leave 2.00 cycles/line untouched,
        # and no ninth hypothesis is on the table — read the kb finding before inventing one, and
        # prefer an experiment that can come back negative informatively over another arm.
        # Loading one chunk ahead ACROSS THE BACK-EDGE is what LLVM cannot fold back into a memory
        # operand, and unlike a `prefetch` instruction a real load is architecturally non-droppable.
        # THE LAST ITERATION IS PEELED, not guarded: preloading inside the loop would either branch
        # every iteration or read one chunk past the end. A masked/over-read here is a guard-page fault
        # on a packed panel — see `directb-masked-oob-guardpage`. Registers: 2·NC+1 (9 at NC=4).
        pre = quote end
        push!(pre.args, :(xc1 = vload($V, xp + i * $sz)))
        for c in 1:NC
            push!(pre.args, :($(Symbol(:a, c, :_, 1)) = muladd($(Symbol(:p, c)), xc1, $(Symbol(:a, c, :_, 1)))))
        end
        for c in 1:NC
            push!(pre.args, :($(Symbol(:p, c)) = vload($V, $(Symbol(:pc, c)) + (i + $W) * $sz)))
        end
        last_ = quote end
        push!(last_.args, :(xc1 = vload($V, xp + i * $sz)))
        for c in 1:NC
            push!(last_.args, :($(Symbol(:a, c, :_, 1)) = muladd($(Symbol(:p, c)), xc1, $(Symbol(:a, c, :_, 1)))))
        end
        load0 = quote end
        for c in 1:NC
            push!(load0.args, :($(Symbol(:p, c)) = vload($V, $(Symbol(:pc, c)) + i * $sz)))
        end
        push!(
            body.args, quote            # multi-statement body: `quote…end`, not `:( a; if … end )`
                nfull = m - rem(m, $W)
                i = 0
                if nfull >= $W
                    $load0
                    while i < nfull - $W
                        $pre
                        i += $W
                    end
                    $last_
                    i += $W
                end
            end
        )
    else
        push!(
            body.args, :(
                nfull = m - rem(m, $(U * W)); i = 0; while i < nfull
                    $full; i += $(U * W)
                end
            )
        )
    end
    # U>1 leaves up to U-1 whole W-chunks before the masked tail — sweep them at U=1 shape.
    if U > 1
        one_ = quote end
        push!(one_.args, :(xc1 = vload($V, xp + i * $sz)))
        for c in 1:NC
            push!(one_.args, :($(Symbol(:a, c, :_, 1)) = muladd(vload($V, $(Symbol(:pc, c)) + i * $sz), xc1, $(Symbol(:a, c, :_, 1)))))
        end
        push!(
            body.args, :(
                n1 = m - rem(m, $W); while i < n1
                    $one_; i += $W
                end
            )
        )
    end
    rmd = quote end
    push!(rmd.args, :(msk = lanes < (m - i)))
    push!(rmd.args, :(xcm = vload($V, xp + i * $sz, msk)))
    for c in 1:NC
        push!(rmd.args, :($(Symbol(:a, c, :_, 1)) = muladd(vload($V, $(Symbol(:pc, c)) + i * $sz, msk), xcm, $(Symbol(:a, c, :_, 1)))))
    end
    push!(
        body.args, :(
            if i < m
                $rmd
            end
        )
    )
    for c in 1:NC
        a1 = Symbol(:a, c, :_, 1)                       # fold the chunk accumulators, then reduce
        red = (U == 1 || U == -1 || fold) ? :($a1) :
            foldl((p, u) -> :($p + $(Symbol(:a, c, :_, u))), 2:U; init = :($a1))
        st = B0 ? :(unsafe_store!(yp, α * sc, $c)) :
            :(unsafe_store!(yp, muladd(β, unsafe_load(yp, $c), α * sc), $c))
        push!(body.args, :(sc = sum($red); $st))
    end
    push!(body.args, :(return nothing))
    return body
end

# gemv-T: column-block (4 cols/pass sharing each x W-chunk) for all n. Sharing x cuts both the small-n
# per-column overhead AND the huge-n x-restream (x exceeds L1 at n≈4096; per-column re-read it n times).
# Route gemv-T to the per-column dot instead of the NC-blocked kernel, inside a cache-geometry WINDOW,
# and only on boxes where that actually wins. PDM: the window is DERIVE, the decision to use it is
# MEASURE — because the sign is µarch-dependent and no formula over detected consts predicts it.
#
# WINDOW (Derive, no literal). Blocking amortises the x RE-READ across NC columns; it can only matter
# when x is not already free to re-read and the op is not compute-bound:
#   `m*n*sizeof(T) > _L2_BYTES`  — past L2 the NC independent accumulators stop being the binding
#                                  resource (below it the op is compute-bound and blocking's ILP wins).
#   `m*sizeof(T) <= _L1_BYTES÷2` — x (length m for the T form) still fits L1 beside the streaming A
#                                  column, so per-column re-reads are free. The ÷2 leaves room for the
#                                  A stream; once x approaches L1 the A traffic evicts it and
#                                  amortising x is the whole game again.
#
# DECISION (Measure, req#8b — a one-box derivation was caught here). Inside that window, per-column
# beats blocked NC=4 by up to 1.35× on Zen4 (16 MB L3, mobile) and NEVER wins on Zen3
# (Zen3, 32 MB L3/CCX, desktop) — measured per-column ÷ blocked, GB/s:
#     n=      128   256   512   768  1024  1536  2048  3072  4096
#   Zen4     0.83  0.90  1.10  1.09  1.22  1.30  1.13  0.80  0.71   ⇒ window real
#   Zen3     0.81  0.86  0.92  0.90  0.97  0.84  0.74  0.74  0.80   ⇒ never
# Shipping the Derive-only version regressed Zen3 gemvT from 1.04/0.94 to **1.00/0.69** vs AOCL. Same
# class as `_ger_np` ("intrinsic per-core property, NO derivable formula, OPPOSITE sign across µarchs"),
# so it gets the same treatment: Preference-pinnable, else auto-measured once per process.
# MEASURE tier (PDM): this is NOT physically predictable, so it must be measured, not guessed.
# Per-column beats blocked NC=4 inside the window by up to 1.35× on Zen4 and NEVER wins on
# Zen3 — per-column ÷ blocked, GB/s:
#     n=      128   256   512   768  1024  1536  2048  3072  4096
#   Zen4     0.83  0.90  1.10  1.09  1.22  1.30  1.13  0.80  0.71
#   Zen3     0.81  0.86  0.92  0.90  0.97  0.84  0.74  0.74  0.80
# Opposite sign across µarchs with no formula over detected consts predicting it — the `_ger_np` shape
# ("intrinsic per-core property, NO derivable formula, OPPOSITE sign across µarchs"). A Derive-only
# version of this route regressed Zen3 gemvT to 0.69 vs AOCL, and a `_double_pumped` default would be a
# 2-point fit dressed up as physics. So: auto-measured once per process, Preference only as the user's
# override AFTER measuring, never as the shipped mechanism.
#
# TWO CI CONSTRAINTS the probe must satisfy — both learned by turning the pipeline red (see
# kb/findings/pureblas-measure-tier-ci-constraints.md):
#   1. TRIM: the probe must be CLOSURE-FREE. Writing its arms as closures over a mutated `j` boxes the
#      capture, and the Box leaks into the trim call graph of every @ccallable reaching gemv-T
#      (dgbtrf/dgels/dgecon/dtrcon/dpocon: "unresolved call … Core.getfield(%new()::Box, :contents)").
#      The juliac pin does NOT protect you — CI validates trim WITHOUT the preference set.
#   2. @noalloc: `trmv!` carries a @strict_contract AllocCheck all-paths proof, and OncePerProcess's
#      one-time-init provably allocates its calibration buffer. The fix is NOT to reshape the probe —
#      it is to PIN the knob in the environments whose hardware is known, exactly as `ger_panel_np` is
#      pinned in `test/Project.toml` ("Freeze ger's panel stream-count so the StrictMode dogfood
#      exercises the SHIPPING path … the dogfood checks alloc-freeness, not perf") and in
#      `juliac/build.jl` for trim. Pinned there, the `@static if` compiles this branch out entirely and
#      the all-paths proof sees only the shipping path. Auto-measurement remains the mechanism for real
#      users on unknown hardware, which is the whole point of the Measure tier.
# ── gemv-T blocked-kernel column count (NC) ─────────────────────────────────────────────────────────
# Candidate set DERIVED from the register file: NC dot accumulators + the shared x vector + one A temp.
# AVX-512 (_NVREG=32) → {4,8,16}; AVX2 (16) → {4,8}. The SELECTION is Measure tier: whether more chains
# pay depends on 512-bit FMA throughput vs latency, which inverts between double-pumped and native-512
# silicon and is not derivable (the `_ger_np` shape). See the routing note in `_gemv_t_simd!` for why
# the existing Zen4 NC sweep does not settle this.
# The column-group widths the sweep in `_gemv_t_simd!` has an arm for; its `Val` ladder spells the same three.
const _GEMVT_NC_ARMS = (4, 8, 16)   # req8-ok: the kernel arms that exist, not a tuning value
const _GEMVT_NC_CANDIDATES = Tuple(c for c in _GEMVT_NC_ARMS if c + 2 <= _NVREG)::Tuple{Vararg{Int}}
# m-unroll for the blocked gemv-T kernel. DERIVED cap: NC·U accumulators + U x-vectors + ~2 temps must
# fit `_NVREG`. At the shipped NC=4 that gives U ≤ 4 on AVX-512 (24 regs) and U ≤ 2 on AVX2 (14).
@inline _gemvt_u_max(nc::Int) = (
    u = 4; while u > 1 && nc * u + u + 2 > _NVREG
        u ÷= 2
    end; u
)
# PDM: Derived — row unroll capped by the register file: NC*U + U + 2 <= _NVREG. | tune: n/a
const _GEMVT_U_PREF = @load_preference("gemvt_u", nothing)
const _GEMVT_U = something(_GEMVT_U_PREF, 1)::Int   # req8-ok: shipped default until the gate says move it
# Runtime-resolved so the force hook can reach it (a const is baked at load and cannot be forced) —
# but resolved ONCE PER PROCESS, never per call.
# ⚠ `_force_knob` reads ENV, and ENV lookup in a BLAS-2 hot path is not free. The first cut called it on
# every gemv, and the gate caught it immediately: Zen5 gemvT n=64 fell 0.959 -> 0.767 and n=128
# 0.860 -> 0.813 with U unchanged at 1, i.e. the instrument itself was the regression, and it also
# compressed the very U differences the experiment existed to resolve. Small-n BLAS-2 amortizes a
# per-call dictionary lookup over very little work — the same class as the kwarg-overhead finding in
# kb/findings/pureblas-gemv.md, where ~200 ns of calling convention dominated a 33 ns kernel.
# ⚠ GATED ON THE PIN, not merely overridden by it. Unpinned, this `OncePerProcess` stays
# reachable from the `gemv!`/`trmv!` @strict_contract, whose AllocCheck proof is ALL-PATHS, and its
# one-time init allocates — one reachable resolver reddens the entire BLAS-2 dogfood item. A pinned
# build must not compile the resolver at all. Mirrors `_measure_gemvt_nc`.
@static if isnothing(_GEMVT_U_PREF)
    # Ref, not OncePerProcess — see `_GEMVN_MINNER_REF`. `PUREBLAS_FORCE_gemvt_u=0` selects the
    # REGISTER-PRELOAD arm (U = -1 inside `_gemv_t_block!`); 0 is otherwise meaningless as an unroll and
    # `_force_knob` already spends -1 on "unset", so it is the one spare value. See the U == -1 branch of
    # the generator for what it tests and why. Env decoding lives in `_init_force_knobs!`.
    const _GEMVT_U_REF = Ref{Int}(_GEMVT_U)
    @inline _gemvt_u() = _GEMVT_U_REF[]
else
    @inline _gemvt_u() = _GEMVT_U_PREF::Int
end
# ── gemv-T A-stream software prefetch distance (bytes; 0 = off) ─────────────────────────────────────
# The prefetch is a HINT (llvm.prefetch): architecturally non-faulting on x86, so reading past the end
# of A is safe and needs no guard page (unlike the masked direct-B loads).
# CANDIDATES ARE DERIVED from the line size — 0 (off) and 2/4/8 lines ahead. Nothing below one line is
# meaningful and beyond ~8 lines the request is evicted before use.
# TIER: MEASURE. Prefetch distance depends on the L2 hit latency and the hardware streamer's own
# aggressiveness — the `_ger_np` class (not predictable from cache SIZE, which is all we detect) — so
# the selection must be measured, and only the BOUNDS are derived. Shipped default 0 until the gate
# moves it; forceable via PUREBLAS_FORCE_gemvt_pf (the value IS the byte distance).
#
# WHY THIS KNOB AND NOT ANOTHER KERNEL SHAPE. Achieved A-stream bandwidth, from the same-run gate
# caches (Zen5, 2.0 GHz locked; bytes = reps·m·n·8 ÷ pooled-median time):
#     n=        64(L1)  128(L2)  256(L2)  512(>L2)  1024   2048   4096
#   AOCL         85.1     74.0     87.9     50.3     49.8   33.1   33.9   GB/s
#   PB blocked   88.6     64.0     63.9     49.9     49.9   35.1   37.2
#   PB per-col   49.8     48.8     61.7     48.2     48.5   40.3   28.7
# PB is pinned at a FLAT 32 B/cycle out of L2 (64.0 and 63.9 GB/s at 2 GHz) while AOCL sustains
# 37-44 B/cy on exactly the same bytes; out of L1 (n=64) PB reaches 44 B/cy and BEATS AOCL, and past
# L2 (n≥512) the two converge because DRAM binds. That localises the whole deficit to L2→L1 stream
# supply and FALSIFIES the two remaining in-kernel suspects on its own: the horizontal reduction and
# the y load/store are one-per-column, so their cost per byte is HIGHEST at n=64 — the cell we win.
# Same argument retires per-call entry overhead. The lever left is the stream, not the loop.
const _GEMVT_PF_CANDIDATES = (0, 2 * _CACHELINE, 4 * _CACHELINE, 8 * _CACHELINE)
# PDM: Measured — prefetch distance depends on L2 hit latency and the hw streamer, neither detected; bounds derived, choice measured. | tune: candidate, 0/2/4/8 lines
const _GEMVT_PF_PREF = @load_preference("gemvt_pf", nothing)
const _GEMVT_PF = something(_GEMVT_PF_PREF, 0)::Int   # req8-ok: shipped default until the gate says move it
# Resolved ONCE PER PROCESS, never per call — an ENV lookup in this hot path is itself a regression
# (it cost Zen5 gemvT n=64 0.959 -> 0.767 with the value unchanged; see `_GEMVT_U_ONCE`).
# ⚠ GATED ON THE PIN, not merely overridden by it. Unpinned, this `OncePerProcess` stays
# reachable from the `gemv!`/`trmv!` @strict_contract, whose AllocCheck proof is ALL-PATHS, and its
# one-time init allocates — one reachable resolver reddens the entire BLAS-2 dogfood item. A pinned
# build must not compile the resolver at all. Mirrors `_measure_gemvt_nc`.
@static if isnothing(_GEMVT_PF_PREF)
    # Ref, not OncePerProcess — see `_GEMVN_MINNER_REF`.
    const _GEMVT_PF_REF = Ref{Int}(_GEMVT_PF)
    @inline _gemvt_pf() = _GEMVT_PF_REF[]
else
    @inline _gemvt_pf() = _GEMVT_PF_PREF::Int
end

# FALSIFIED-DERIVATION LITERAL (2026-08-19): the duel here has been dormant (an `if false`) since
# 2026-08-08 — every path already returned 4 — so the OncePerProcess was a resolver wrapped around a
# constant. Collapsed to that constant. The tier is stated honestly: this is NOT Measure and should
# not pretend to be. The project's own latency x throughput criterion (_ILP_TARGET, cpuinfo.jl)
# predicts EIGHT chains; every box on the fleet measures 4 best, monotonically worse at 8 and 16. A
# derivation that predicts the wrong answer is falsified, and a falsified-derivation literal is a
# better resting state than a live duel: reproducible, const-folding, and trim-safe.
# _GEMVT_NC_CANDIDATES, the Val ladder and PUREBLAS_FORCE_gemvt_nc are retained above — forcing an arm
# through bench/plots.jl is how the measured tables in this file were produced and how the next
# attempt must be measured.
# PDM: Literal — column count per pass; 4 on every microarchitecture. | tune: no, µarch-invariant
const _GEMVT_NC_PREF = @load_preference("gemvt_nc", nothing)
const _GEMVT_NC = something(_GEMVT_NC_PREF, 4)::Int   # req8-ok: falsified-derivation literal, see table above
# ⚠ THE HOOK ABOVE WAS DEAD UNTIL 2026-08-20. The comment promised `PUREBLAS_FORCE_gemvt_nc` reached
# the real entry path, but `_gemvt_nc()` returned a plain const — so every run labelled `nc=8` or
# `nc=16` silently executed NC=4, and the two would agree, which reads as "the default is right".
# Same class as the dead `axpy_unroll`/`axpy_dram` hooks (fc825c7): listed as forceable, never read.
# The null test that exposes it is forcing a knob to the value it ALREADY has and checking the arm
# actually changed. Ref, not OncePerProcess — see `_GEMVN_MINNER_REF`.
@static if isnothing(_GEMVT_NC_PREF)
    const _GEMVT_NC_REF = Ref{Int}(_GEMVT_NC)
    @inline _gemvt_nc() = _GEMVT_NC_REF[]
else
    @inline _gemvt_nc() = _GEMVT_NC_PREF::Int
end

# gemv-T blocked-vs-per-column ROUTE, as a 3-valued MODE (not a Bool) so the RESIDENCY arm is itself
# forceable/shippable:
#   0 = blocked kernel at every size (the residency window never opens)
#   1 = per-column inside the derived window `A > L2 && x ≤ L1/2`, blocked outside   ← the old `true`
#   2 = per-column at every size (the residency guard is DISABLED)
# Mode 2 exists because the guard `A ≤ L2 ⇒ blocked` was itself only ever measured on Zen4, and Zen5's
# two worst gemvT cells (n=128/256) sit inside it.
# A Bool Preference (the historical spelling, still in test/Project.toml and juliac/build.jl) maps
# false→0, true→1, so pinned/trim builds keep their exact behaviour.
#
# ⚠⚠ THE ROUTING IS FALSIFIED AS THE LEVER — DO NOT RE-CHASE. Measured 2026-08-08, every box
# freq-locked (`fleet_freqlock.sh verify` achieved 2807 / 3675 / 1981 MHz), each arm a FULL
# `bench/plots.jl bench op=gemvT` with PB+OpenBLAS+AOCL measured in the SAME run, forced through the
# real entry path with `PUREBLAS_FORCE_gemvt_perscan`. Gate = min(vs OB, vs AOCL), pooled-quantile
# median:
#     Zen5  n=  64     128    256    512    1024   2048   4096
#       mode 0  ← ships     1.018  0.863  0.733  0.991  1.012  1.061  1.092
#       mode 1              1.013  0.855  0.735  0.974  0.906  0.918  1.044
#       mode 2              0.587  0.646  0.703  0.977  0.921  0.927  0.805
#     Zen4
#       mode 1  ← ships     1.046  1.030  0.986  1.088  1.175  1.044  1.101
#       mode 0              1.038  1.034  0.989  1.033  0.939  0.956  1.096
#     Zen3
#       mode 0  ← ships     1.101  1.026  1.037  1.024  0.971  0.942  1.030
#       mode 1              1.105  1.026  1.023  0.977  0.970  0.686  1.074
#       mode 2              0.853  0.870  1.004  0.973  0.969  0.687  0.787
# EVERY box's shipped mode is already the best of the three at every size — the probe above picks
# correctly on all of them, and mode 2 (per-column with the residency guard off) is catastrophic on
# both boxes that ran it. The decisive cell is Zen5 n=256: blocked gives 0.733 and per-column 0.703,
# i.e. TWO STRUCTURALLY UNRELATED KERNELS land within 4% of each other while AOCL is 37% ahead of
# both. A deficit that survives swapping the whole kernel is not IN the kernel choice, so no routing
# change can close it. (Zen4 mode 2 was not run: its contention guard refused twice, and with mode 2
# dead 13/14 on the other two boxes the arm did not deserve a third slot.)
# PDM: Measured — the best per-scan choice differs between machines, and no cache size or width predicts it. | tune: not yet
const _GEMVT_PERSCAN_PREF = (
    _p = @load_preference("gemvt_perscan", nothing);
    _p isa Bool ? (_p ? 1 : 0) : _p
)
@static if isnothing(_GEMVT_PERSCAN_PREF)
    # DUEL DELETED 2026-08-19 — it was shipping a 27% regression once every ~6 processes.
    # Resolved across 6 fresh processes per box: Zen4 1,1,1,1,1,1 but Zen3 0,0,0,0,1,0. The
    # full-run fleet table above says Zen3 wants mode 0 at EVERY size and that mode 1 costs it
    # gemvT@2048 = 0.942 -> 0.686. So one Zen3 process in six silently shipped that, with nothing in
    # the output to say which arm ran — and gemvT@2048 is itself an open gate task.
    #
    # WHY THE PROBE LOST TO THE TABLE: it timed 5 interleaved reps of one shape INSIDE the window, in
    # process, against a `_dot_simd` column loop. The table is a full `bench/plots.jl op=gemvT` per
    # arm, every box freq-locked, PB+OpenBLAS+AOCL measured in ONE run, forced through the real entry
    # path. When a 5-rep micro-probe and the gate disagree, the gate wins — the standing rule here.
    # The probe's own comment already conceded it 'only ever probes INSIDE the window'.
    #
    # Value comes from `_at_gemvt_perscan` (cpuinfo.jl), which is a KEYED LITERAL, not a derivation —
    # see there for why no mechanism is claimed and why mode 0 is the default for unseen hardware.
    # Ref, so `PUREBLAS_FORCE_gemvt_perscan` still reaches the real entry path; that hook is how the
    # authoritative table was produced, so it must outlive the duel.
    const _GEMVT_PERSCAN_REF = Ref{Int}(_at_gemvt_perscan(_HW))
    @inline _gemvt_perscan_mode() = _GEMVT_PERSCAN_REF[]
else
    @inline _gemvt_perscan_mode() = _GEMVT_PERSCAN_PREF::Int
end
# The two WINDOW BOUNDS, pinnable since 2026-08-21. Defaults are the values that were hardcoded in the
# predicate below (`_L2_BYTES`, `_L1_BYTES ÷ 2`), so an unpinned build routes IDENTICALLY — asserted in
# test/autotune_tests.jl rather than asserted in prose.
# PDM: Measured — window's lower edge; no formula places it (see gemvt_perscan). | tune: candidate, cache-boundary set
const _GEMVT_PERCOL_AMIN = @load_preference("gemvt_percol_amin", _at_gemvt_percol_amin(_HW))::Int
# PDM: Measured — window's upper edge, and the one worth money (Zen5 wants 4 KiB, not L1/2). | tune: candidate
const _GEMVT_PERCOL_XMAX = @load_preference("gemvt_percol_xmax", _at_gemvt_percol_xmax(_HW))::Int
@inline function _gemvt_perscan(m::Int, n::Int, ::Type{T}) where {T}
    mode = _gemvt_perscan_mode()                     # ONE resolution per call, as before
    mode >= 2 && return true                         # per-column everywhere (instrument arm)
    return mode == 1 && m * n * sizeof(T) > _GEMVT_PERCOL_AMIN && m * sizeof(T) <= _GEMVT_PERCOL_XMAX
end

@inline _gemv_t_simd!(m::Int, n::Int, α::T, A, x, β::T, y, b0::Val{B0}) where {T <: BlasReal, B0} =
    _gemv_t_simd!(m, n, α, A, x, β, y, b0, !_gemvt_perscan(m, n, T))

# ── gemv-T PANEL SHAPE (NC columns × U row-chunks) — DERIVE tier, no measurement ─────────────────────
#
# gemv-T has ZERO reuse of A: every element is read once, so the kernel is a pure streaming problem and
# the only question is how many 64 B lines it can keep in flight. Two detected constants fix the shape.
#
# 1. WHEN the deep shape is needed — L2 RESIDENCY. While A is served from L2 the fill path, not the
#    memory system, sets the rate, and covering the L2→L1 latency needs many lines named per loop body.
#    Once A exceeds L2 the memory system is the limit, extra concurrent streams stop paying, and the
#    narrow shape (fewer live registers, shorter epilogue) is better. Predicate: `m·n·sizeof(T) ≤ _L2_BYTES`.
# 2. HOW deep it may go — THE REGISTER FILE. The folded kernel holds NC accumulators + U x-vectors +
#    ~2 temps, so the deep shape is legal iff `NC + U + 2 ≤ _NVREG`. This is what makes the choice
#    adapt instead of being a per-µarch table.
#    ⚠ NOTE THE INEQUALITY DOES NOT EXCLUDE AVX2: 8+4+2 = 14 ≤ 16, so Zen3 takes the deep shape too
#    (its L2 is 512 KiB, so the window is n ≤ 256 for Float64 rather than n ≤ 362). An earlier draft of
#    this comment asserted AVX2 would fall back — that was wrong, and checked only after writing it.
#    Whether 14-of-16 YMM leaves enough headroom on AVX2 is an EMPIRICAL question the fleet validation
#    answers; if Zen3 regresses, the missing physical term is register HEADROOM (14/32 is comfortable,
#    14/16 is not), and it must be derived, not fitted after the fact.
#
# WHY THIS IS A DERIVATION AND NOT A FIT. The rate is set by lines-in-flight vs fill latency, and both
# bounds above are inequalities over detected constants — nothing here is a tuned number. The measured
# Zen5 pure-load surface (bench/probes/l2_indep_streams.jl, L2-resident, startup subtracted) is the
# VALIDATION of the formula, not its source:
#     streams×burst   1×1    2×1    4×1    8×1    8×2    8×4    4×4
#     B/cy           21.4   33.7   34.0   34.6   35.1   47.3   35.3
# Only the 8×4 corner clears the plateau, and it needs BOTH legs — which is exactly why NC alone and U
# alone each measured dead, and why the NC=8×U=4 PAIR also measured dead until the LSR address chain
# was removed (see `_gemv_t_block!`): before that, "8 streams" was 4 streams plus a dependency.
#
# `_NVREG` and `_L2_BYTES` are compile-time consts, so this const-folds to a branch on m·n and stays
# trim-safe — and, unlike the `OncePerProcess` tuner it replaces, it allocates nothing, which is what
# keeps `gemv!`'s all-paths @noalloc contract provable.
#
# ⚠⚠ RETRACTION — WHAT THIS DOES AND DOES NOT FIX. An earlier revision of this file claimed the deep
# shape took Zen5 from 0.742 to 1.065 at n=256 and made real gemv-T pass at every size. THAT WAS
# MEASURED ON A BOX WHOSE FREQUENCY LOCK HAD SILENTLY DROPPED (verified afterwards at 4841 MHz against
# a 2000 MHz base). Worse, the A/B was TWO SEPARATE `plots.jl` invocations — deep-ON full-arm, then
# deep-OFF `arms=pb` — so a clock floating BETWEEN invocations does not cancel the way it does inside
# a same-run ratio. "The reference cancels" is true within a run and was applied across runs.
# Re-measured on the re-locked box, clock verified 1991 MHz BEFORE and 1990 MHz AFTER:
#     n=          64     128    256    512    1024   2048   4096
#   deep ON     1.097  0.848  0.747  1.012  1.012  1.040  1.034
#   deep OFF    0.914  0.856  0.762  1.017  1.013  1.050  1.045
# THE HONEST RESULT: the deep shape fixes n=64 (+20% here, +15.6% Zen4, +28% Zen3) and does NOTHING at
# n=128/256, which stay at 0.85/0.75 — the cells this campaign set out to close are STILL OPEN. That is
# consistent with Zen4 and Zen3, whose A/Bs ran on verified-locked boxes and also gained only at n=64;
# Zen5 looked different solely because of the unlocked measurement.
# What survives and is worth keeping: the shape itself (a real +20% at n=64 on every box), and the LSR
# address-chain finding in `_gemv_t_block!` — every NC>=8 arm before that fix was four streams plus a
# dependency, so those older tables measured something other than what they claimed. But the L2-resident
# deficit at n=128/256 on native-512 Zen5 is NOT explained and NOT closed. Do not read the pure-load
# surface above as a solution to it — it explains why 8x4 beats 4x1 in a synthetic loop, and that gain
# does not transfer to the live kernel at those two sizes.
# `PUREBLAS_FORCE_gemvt_deep=0` disables the derived shape so the fleet validation can A/B it against
# the narrow one IN ONE RUN. Gated on the pin like every other resolver here, so a pinned build (tests,
# juliac) compiles it out and the all-paths @noalloc proof never sees a OncePerProcess.
# PDM: Derived — NC=8 x U=4 gated on A <= L2 and the register budget; both detected consts. | tune: n/a
const _GEMVT_DEEP_PREF = @load_preference("gemvt_deep", nothing)
@static if isnothing(_GEMVT_DEEP_PREF)
    # Ref, not OncePerProcess — see `_GEMVN_MINNER_REF`.
    const _GEMVT_DEEP_REF = Ref{Int}(1)
    @inline _gemvt_deep_on() = _GEMVT_DEEP_REF[] != 0
else
    @inline _gemvt_deep_on() = _GEMVT_DEEP_PREF::Bool
end
# Half-width vectors for the deep shape, Derive tier. On a part that runs 512-bit operations as two
# 256-bit halves (`_double_pumped`), halving the width costs no arithmetic throughput. What it changes
# is line splits: when `lda·sizeof(T)` is not a multiple of the cache line, most columns start
# mid-line, so every full-width load (one whole line) straddles two lines, where only one of each
# pair of half-width loads does. That matters while A is cache-resident (load-port bound) and not
# once it streams from memory (bandwidth bound), hence `A ≤ L3`.
# Measured on Zen4, gemv 'T', ps per element: m = 480 / 496 (aligned) 80.9 / 81.6 full vs 80.6 / 81.1
# half; m = 505 (misaligned) 99.7 full vs 86.6 half. Gate rows with 505-row A at n = 131…2880 all
# gain; n = 2100 square (35 MB, misaligned, from memory) loses with half width, which `A ≤ L3`
# excludes. `nroute`, not the band's own n, so every band of a column split makes the same choice.
@inline _gemvt_half(::Type{T}, m::Int, n::Int, lda::Int) where {T} =
    _double_pumped(_HW) && !iszero((lda * sizeof(T)) % _CACHELINE) && m * n * sizeof(T) <= _L3_BYTES

@inline function _gemvt_deep(::Type{T}, m::Int, n::Int, lda::Int) where {T}
    (_GEMVT_NC_DEEP + _GEMVT_U_DEEP + 2) <= _NVREG || return false
    _gemvt_deep_on() || return false
    m * n * sizeof(T) <= _L2_BYTES && return true   # compute-bound: the original gate, unchanged
    return _gemvt_x_l1_resident(T, m, lda)
end

# PAST L2 the shape is not automatically right, and the criterion is x, not A. The 8x4 body is
# LOAD-SLOT bound ([[gemvt-falsified-req8-lint]]): it issues one x-load per 8 FMAs where NC=4/U=1
# issues one per 4. That halving only pays while those x loads HIT IN L1, and x leaves L1 two ways —
# by CAPACITY as m (the reduction length) grows, and by CONFLICT when the NC column streams sit a
# whole L1 way period apart, which puts all 8 of them on the same sets.
# Measured on Zen4 2026-09-11 (Zen4, freq-locked, 18 shapes, ONE SHAPE AND ONE ARM PER PROCESS,
# forced through this real entry path; ratio = 8x4 ÷ NC=4, `bench/probes/gemvt_nc8u4_crossover.jl`):
#     m     2100  2200  2350  2500 |2560| 2650  2800  3000 |3072| 3200 |3584| |4096| 4200 |9216|
#   ratio   1.125 1.106 1.103 1.097|0.995|1.093 1.051 1.040|0.962|1.002|0.936| |0.920|0.961|0.890|
#                                   ^alias                  ^alias        ^alias ^alias ^cap ^alias
# Both terms are needed and each alone is FALSIFIED — see the kb finding:
#   • A/L3 capacity fitted the five SQUARE sizes and looked like a clean crossover at ~3xL3. Killed by
#     a controlled pair: 2100x4200 and 4200x2100 have IDENTICAL A/L3 = 4.21 and opposite outcomes
#     (1.125 vs 0.961). The square sweep merely had m rising in lockstep with A.
#   • A pure-m (or pure x/L1) rule fitted it too. Killed by a REGISTERED PREDICTION: at fixed n=2100,
#     m = 2560 -> 3000 -> 3072 -> 3200 alternates the alias bit and the ratios are NON-monotone
#     (0.995, 1.040, 0.962, 1.002). A pure-m rule requires monotonicity.
# CROSS-CHECKED on Zen5 (48 KiB/12-way L1 — note the way period is the SAME 4096 B, since
# 48K/12 = 32K/8, so the alias term transfers unchanged). Same probe, same regime, n=2100:
#     m     2100 |3072| 3200  4000  4800
#   ratio   1.071|0.990|1.009 1.023 1.033
#                 ^alias
# The alias term REPRODUCES INDEPENDENTLY: 3072 is the only loss on that box and it sits BETWEEN two
# winners, so the non-monotonicity is not a Zen4 artifact.
# ⚠ PDM: BOTH terms are Derived, and the second one only after a false start worth recording.
#   • ALIAS: the way period is `_L1_WAY_BYTES`, already divided by the DETECTED `_L1D_ASSOC`
#     (byte-scaled here rather than via level3's doubles-only `_alias_ld`, which is included after this
#     file and would also be wrong for F32).
#   • CAPACITY: plain `x <= _L1_BYTES` — x must FIT in L1. An earlier `3/4 * _L1_BYTES`, fitted on
#     Zen4 alone between m=3000 (24000 B, 1.040) and m=3200 (25600 B, 1.002), was FALSIFIED by
#     Zen5: m=4800 is x/L1 = 0.78 there and still WINS (1.033), so the bound is not an L1 fraction.
#     Plain L1 captures strictly more wins with no regression on either box — on Zen4 it admits m=3200
#     (1.002, a harmless neutral) and still excludes m=4200 (33600 B, 0.961). That Zen4 boundary is
#     SHARP at L1: 2.5% over capacity and the shape loses.
# ⚠ UNTESTED BAND: on Zen5, x between 38400 B (largest measured, 1.033) and 49152 B (this bound) has
# no data. Zen4's transition is sharp at its own L1, which is why the bound is written as capacity.
@inline function _gemvt_x_l1_resident(::Type{T}, m::Int, lda::Int) where {T}
    return m * sizeof(T) <= _L1_BYTES &&
        (lda * sizeof(T)) % _L1_WAY_BYTES != 0
end
# Columns per pass of the deep shape: `_GEMVT_NC_DEEP` (true) or half of it.
# A pass over NC columns reads NC·m elements of A and the m of x, and the next pass reads x again. x
# is still in L1 then only if a pass fits L1 with one way to spare. Where 8 columns do not fit and 4
# do, 4 columns save the reload of x from L2 in every pass; where neither fits, 8 columns reload it
# half as often. With A past L2 the columns come from L3 and 8 of them per pass are the faster shape.
# PDM: Derived — (NC + 1)·m·sizeof(T) against `_L1_BYTES - _L1_WAY_BYTES`, and A against `_L2_BYTES`.
# `n` is the column count of the whole problem, so every band of a column split makes one choice.
# Zen4 (32 KiB, 8 ways: 8 columns up to m = 398, 4 up to 716), A of 0.5 MiB, time with 8 columns /
# time with 4: m = 128 1.01, 256 1.01, 448 1.01, 480 1.04, 505 1.07, 640 1.06, 800 1.00, 1000 0.92,
# 1400 0.91; m = 505 with A of 1 MiB 1.04, of 1.5 MiB 0.98, of 1.8 MiB 0.97.
@inline function _gemvt_deep_wide(::Type{T}, m::Int, n::Int) where {T}
    room = _L1_BYTES - _L1_WAY_BYTES
    return (_GEMVT_NC_DEEP + 1) * m * sizeof(T) <= room || (_GEMVT_NC_DEEP ÷ 2 + 1) * m * sizeof(T) > room ||
        m * n * sizeof(T) > _L2_BYTES
end
# PDM: Literal — one x-load per 8 FMAs, the load:FMA ratio clearing the MLP plateau; _NVREG-guarded.
const _GEMVT_NC_DEEP = 8      # one x-load per 8 FMAs: the load:FMA ratio that clears the plateau
# PDM: Literal — 4 lines per stream, so NC*U = 32 lines named — enough to cover L2.
const _GEMVT_U_DEEP = 4       # 4 lines per stream per body ⇒ NC·U = 32 lines named, enough to cover L2

# `blk`-explicit entry: `true` forces the NC=4 blocked kernel regardless of `_gemvt_perscan`.
# Exists for callers whose regime the perscan probe does NOT represent — the probe measures a CLEAN
# standalone sweep, but `_laqps!`'s F-build re-sweeps the SAME trailing block once per panel column;
# in that repeated-sweep regime blocked won on Zen4 at EVERY size measured (in-context replay
# 38 vs 30 GB/s at the n=2048 trailing shape; live geqp3 1.03-1.34x at n=256..2048) even though the
# clean standalone probe ranks per-column ahead there (probe-regime-must-match-live).
# The NC-column sweep of `_gemv_t_simd!`, lifted out so NC is a `Val` the caller picks at runtime.
# Returns the first column index NOT covered (the caller's remainder loop starts there).
# `half` selects half-width vectors for the U=4 arm only, the one the deep shape runs.
@inline function _gemvt_cols!(
        ::Val{NC}, ::Val{B0}, u::Int, pf::Int, half::Bool, yptr, Aptr, xptr, lda::Int, m::Int, n::Int,
        α::T, β::T, sz::Int
    ) where {NC, B0, T <: BlasReal}
    j = 0
    while j + NC <= n
        p = yptr + j * sz; qs = _colbases(Aptr + j * lda * sz, lda, sz, Val(NC))
        if pf >= 8 * _CACHELINE                                                # req8-ok: candidate arm
            _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(1), Val(8 * _CACHELINE), Val(false))
        elseif pf >= 4 * _CACHELINE                                            # req8-ok: candidate arm
            _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(1), Val(4 * _CACHELINE), Val(false))
        elseif pf >= 2 * _CACHELINE                                            # req8-ok: candidate arm
            _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(1), Val(2 * _CACHELINE), Val(false))
        elseif u == -1
            _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(-1), Val(0), Val(false))  # req8-ok: candidate arm
        elseif u >= 4
            half ? _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(4), Val(0), Val(true)) :  # req8-ok: candidate arm
                _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(4), Val(0), Val(false))
        elseif u >= 2
            _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(2), Val(0), Val(false))  # req8-ok: candidate arm
        else
            _gemv_t_block!(p, qs, xptr, m, α, β, Val(NC), Val(B0), Val(1), Val(0), Val(false))
        end
        j += NC
    end
    return j
end

@inline _gemv_t_simd!(
    m::Int, n::Int, α::T, A, x, β::T, y, b0::Val{B0}, blk::Bool
) where {T <: BlasReal, B0} = _gemv_t_simd!(m, n, α, A, x, β, y, b0, blk, n)

# `nroute` is the UNDIVIDED COLUMN COUNT — gemv-T's mirror of gemv-N's `mroute`, and a req#11
# requirement for the same reason. gemv-T splits COLUMNS (each `y[j]` owns its whole m-chain and the
# bands are write-disjoint), and two decisions read the A byte count that a column split shrinks:
# `_gemvt_perscan`, which chooses per-column against NC-blocked, and `_gemvt_deep` below, which
# switches the ACCUMULATOR COUNT (`_GEMVT_NC_DEEP`/`_GEMVT_U_DEEP`) and so the fold tree. A band that
# flipped either would reduce each `y[j]` by different arithmetic.
#
# The m-only checks beside them need nothing: `m * sizeof(T) <= _GEMVT_PERCOL_XMAX` and
# `_gemvt_x_l1_resident(T, m, lda)` are keyed on `m`, which a column split does not move.
@inline function _gemv_t_simd!(
        m::Int, n::Int, α::T, A, x, β::T, y, ::Val{B0}, blk::Bool, nroute::Int
    ) where {T <: BlasReal, B0}
    GC.@preserve A x y begin
        # `_ptr` not `pointer`: the C-ABI entry passes raw `Ptr` vectors (a pointer IS the densest
        # unit-stride representation) and `pointer(::Ptr)` is undefined. `_ptr(::Ptr) = p` /
        # `_ptr(a) = pointer(a)` const-folds either way, so the native path is unchanged.
        Aptr = pointer(A); xptr = _ptr(x); yptr = _ptr(y); lda = stride(A, 2); sz = sizeof(T)
        # Column blocking exists to amortise the x RE-READ across NC columns. It only pays in two
        # regimes, and LOSES between them — route on the physics rather than blocking unconditionally.
        #   • A ≤ L2: compute-bound, and the NC independent dot accumulators supply the ILP. Blocked.
        #   • x no longer L1-resident against the A stream: per-column would re-stream x from L2/DRAM
        #     n times (x traffic ≈ A traffic at n=4096!), so amortising it is the whole game. Blocked.
        #   • in between — A past L2 but x still comfortably L1-hot — re-reading x is free, and the
        #     blocked kernel's extra concurrent A-column streams only cost prefetch/TLB. Per-column.
        # Measured (Zen4, freq-locked, GB/s; per-column ÷ blocked NC=4):
        #     n=      128    256    512    768   1024   1536   2048   3072   4096
        #   ratio    0.83   0.90   1.10   1.09   1.22   1.30   1.13   0.80   0.71
        # `_gemvt_perscan` below reproduces every one of those crossovers on this box: blocked at
        # 128/256 (A ≤ L2) and at 3072/4096 (x > L1/2), per-column at 512…2048. DERIVE tier — pure
        # cache geometry over detected consts, no new knob. The per-column arm reuses this function's
        # OWN remainder path (`_dot_simd` per column), so it is a routing change, not a new kernel:
        # isolating it showed per-column `_dot_simd` already recovers 1.08-1.21x of the 1.09-1.35x, i.e.
        # the deficit is the BLOCKING, not the kernel.
        # NC=4 columns (⇒ 4 dot accumulators) per block. MEASURED-AND-KEPT, not an unexamined literal:
        # the standing hypothesis was that 4 chains half-fill Zen4's 2 FMA/cyc × ~4-cyc-latency pipe and
        # that ≥8 would close the mid-n gemvT miss. FALSIFIED 2026-07-31 (Zen4, freq-locked, GF/s,
        # same-process A/B over the @generated Val{NC}):
        #     n=  256   512  1024  2048  4096
        #  NC=2  20.59 15.88 14.27  7.28  7.13
        #  NC=4  20.71 16.61 14.04  8.43  8.06   ← ships
        #  NC=8  21.07 15.66 14.84  8.36  6.89
        #  NC=16 18.92 11.58 10.87  7.23  7.24
        # NC=8 wins only at 256 (+1.7%) and 1024 (+5.7%) and LOSES at 512 (−5.7%), 2048 and 4096 (−14.5%);
        # NC=16 is uniformly worse. So this is not ILP-starved, and a size-switched NC would buy the
        # n=1024 cell (0.948 vs AOCL) by giving back others — a new tuning knob for a net wash. Left at 4.
        # NOTE this also retires the `_gemvt_nc` Measure-tier constant referenced in comments elsewhere
        # (e.g. banded_chol.jl): it was never implemented, and the measurement above says it should not be.
        # ⚠ THE SWEEP ABOVE IS ZEN4-ONLY, AND ON ZEN4 THREE OF ITS FIVE COLUMNS ARE NOT LIVE. Re-read it
        # against the routing: `_gemvt_perscan` is TRUE on Zen4, so n=512…2048 take the PER-COLUMN arm
        # there — NC never applies. The cells where NC=8 actually loses on Zen4 are exactly the ones the
        # blocked kernel does not run. Where blocked IS live on Zen4 (n=256, A ≤ L2) NC=8 WINS (+1.7%),
        # and n=256 is Zen4's only gemvT miss (0.978).
        # And perscan is FALSE on Zen5 and Zen3, so those boxes take blocked at EVERY size — a regime the
        # sweep never covered. Zen5 is where this hurts: 0.863 at n=128 and 0.747 at n=256, the worst
        # gemv cell on the fleet, both A ≤ L2 and both on this NC=4 kernel that Zen4 runs at 0.978.
        # AOCL (disassembled 2026-08-08, `bli_dgemv_t_zen_int_avx512`): NC=8 accumulators, m unrolled ×4
        # (32 rows/iteration, 1 x-load per 8 FMAs), no prefetch and no non-temporal stores anywhere in
        # its 2.6 KB. Our NC=4 with no m-unroll is the whole structural delta. Native-512 Zen5 has twice
        # Zen4's 512-bit FMA throughput, so 4 dependent chains cover Zen4's pipe and starve Zen5's —
        # consistent with the collapse being confined to the compute-bound A ≤ L2 regime and recovering
        # to 0.99–1.06 past L2 where memory hides it.
        # So NC is Measure tier (it inverts across µarchs — the `_ger_np` shape), with the candidate set
        # DERIVED from the register file. This does NOT re-open the sweep's finding: that measured Zen4
        # cells which route per-column, on one box.
        # NC AND U ARE NOW FORCEABLE TOGETHER, which is the point of this shape. Each was falsified
        # ALONE — NC swept at U=1, U swept at NC=4 (tables in `_measure_gemvt_nc`) — but AOCL's
        # `bli_dgemv_t_zen_int_avx512` is NC=8 **and** U=4 simultaneously: 32 rows per iteration, one
        # x-load per 8 FMAs. That pairing is the one cell of the grid neither sweep visited, and it is
        # the last structural delta left after routing, per-column and prefetch all died. Both knobs
        # resolve at RUNTIME so `PUREBLAS_FORCE_gemvt_nc` × `PUREBLAS_FORCE_gemvt_u` reaches this real
        # entry path; a compile-time const cannot be forced, which is how the first attempt at the U
        # experiment silently measured U=1 three times.
        # ⚠ TWO TRAPS FOR THE NEXT GRID, both found by reading this ladder rather than the results.
        # (1) There must be a branch per candidate NC or the force silently lands on a neighbour: the
        #     first version of this ladder had only 8 and 4, so a run labelled `nc=16` actually
        #     executed NC=8 and was recorded as a distinct arm. Val(16) is a real branch now.
        # (2) `pf > 0` takes priority inside `_gemvt_cols!` and pins U to 1 — so a forced prefetch
        #     distance cannot be combined with an unroll. The prefetch arm is falsified, so this is
        #     left as-is deliberately; do not read a `pf=… u=4` run as having tested both.
        # DERIVED shape first (see `_gemvt_deep`). The force hooks below remain ONLY as instrument
        # arms; in a pinned build their resolvers are compiled out entirely, so the shipping path is
        # this branch plus a const-folded comparison on m*n.
        u0 = _gemvt_u(); pf0 = _gemvt_pf(); nc0 = _gemvt_nc()
        # `pf` does NOT gate the deep shape. It used to (`&& pf0 == 0`), so a `gemvt_pf` pin — which
        # `tune!()` writes from ONE size where the deep shape is not the incumbent — switched the deep
        # shape off at every size. Zen5 pinned pf=128 and paid for it; paired A/B there, deep /
        # pf=128: 0.844 @64, 0.850 @128, 0.724 @256 (the gate cells were 0.855 / 0.737), while pf=128
        # wins where deep is ineligible, 1.025 @512, 1.044 @1024. So the prefetch distance applies only
        # to the non-deep kernel below (bench/probes: zen5_gemvt_pf.jl).
        # `nroute`, NOT `n`: the deep shape changes the accumulator count, hence the fold tree.
        if _gemvt_deep(T, m, nroute, lda) && nc0 == 4 && u0 == 1
            half = _gemvt_half(T, m, nroute, lda)
            jd = !blk ? 0 : _gemvt_deep_wide(T, m, nroute) ?
                _gemvt_cols!(Val(_GEMVT_NC_DEEP), Val(B0), _GEMVT_U_DEEP, 0, half, yptr, Aptr, xptr, lda, m, n, α, β, sz) :
                _gemvt_cols!(Val(_GEMVT_NC_DEEP ÷ 2), Val(B0), _GEMVT_U_DEEP, 0, half, yptr, Aptr, xptr, lda, m, n, α, β, sz)
            @inbounds while jd < n
                sd = _dot_simd(m, Aptr + jd * lda * sz, xptr, T)
                yjd = unsafe_load(yptr, jd + 1)
                unsafe_store!(yptr, (B0 ? zero(T) : β * yjd) + α * sd, jd + 1)
                jd += 1
            end
            return y
        end
        u = u0; pf = pf0; nc = nc0
        j = !blk ? 0 :
            nc >= 16 ? _gemvt_cols!(Val(16), Val(B0), u, pf, false, yptr, Aptr, xptr, lda, m, n, α, β, sz) :  # req8-ok: candidate arm
            nc >= 8 ? _gemvt_cols!(Val(8), Val(B0), u, pf, false, yptr, Aptr, xptr, lda, m, n, α, β, sz) :  # req8-ok: candidate arm
            _gemvt_cols!(Val(4), Val(B0), u, pf, false, yptr, Aptr, xptr, lda, m, n, α, β, sz)
        @inbounds while j < n           # remainder columns: per-column dot
            s = _dot_simd(m, Aptr + j * lda * sz, xptr, T)
            yj = unsafe_load(yptr, j + 1)
            unsafe_store!(yptr, (B0 ? zero(T) : β * yj) + α * s, j + 1)
            j += 1
        end
    end
    return y
end

# y := β·y + α·op(A)·x. trans: false=N, true=T/C; cj: conjugate (op='C').
# Complex unit-stride L2 eligibility (mirror _l2_simd_ok for the complex SIMD paths).
@inline function _l2c_ok(A, x, y, incx::Integer, incy::Integer)
    T = eltype(A)
    return incx == 1 && incy == 1 && T <: BlasComplex && eltype(x) === T && eltype(y) === T &&
        _strided1(A) &&
        _dense1(x) && _dense1(y)
end
# Dual-pair L2 eligibility (docs/src/dual_l2.md §3): the type-level mirror of `_l2c_ok`. `_pairT` is false for
# every type in the main env, so this folds away there and the --trim build never sees the pair branches.
@inline function _l2p_ok(A, x, y, incx::Integer, incy::Integer)
    T = eltype(A)
    return incx == 1 && incy == 1 && _pairT(T) && eltype(x) === T && eltype(y) === T &&
        _strided1(A) &&
        _dense1(x) && _dense1(y)
end

# Complex gemv-N row-tile height (in W-complex vectors). Each y-tile is a Vec{2W} accumulator (AVX2 →
# 2 ymm each). gemvN is ILP-bound: more independent tiles hide Zen3's fma latency — but 2W-wide accs
# eat the 16-ymm file fast, so MR=4 (4 chains, ~14 ymm) is the measured AVX2 optimum (MR=5 spills,
# split-accumulators need MR too small to amortize A). AVX-512's 32 zmm has ample room. Swept per box.
# PDM: Literal — row-tile height of `_gemv_n_cmplx!`, which no BLAS entry calls, so no call reads it. | tune: n/a
const _CGEMV_MR = @load_preference("cgemv_mr", 4)::Int
# Complex gemv-T/C column-block width (cols/pass). NC=4 both ISAs: AVX2 via half-width Vec{W} accs (see
# _CGEMVT_HALF below), AVX-512 via full-width Vec{2W}. Sharing xc + its swap across the block is the win
# (1 shuffle feeds NC cols, x streamed once per block).
# LIVE: `_gemv_tc_cmplx!` runs this block width whenever A is L2-resident, and as its fall-through arm;
# `_cgemvt_cfg` chooses the width only once A is past L2.
# PDM: Literal — column block of the L2-resident complex gemv-T/C regime; 4 beats 8 there (table in `_gemv_tc_cmplx!`), measured on Zen4 ONLY. | tune: candidate
const _CGEMVT_NC = @load_preference("cgemvt_nc", 4)::Int
# AVX2: accumulate gemvT/C in native ymm (Vec{W}) so NC=4 columns fit → 4 concurrent load streams (see
# _gemv_tc_block_cmplx!). AVX-512 keeps full-width Vec{2W} (32 zmm has room, already gates).
# ⚠ MOVED UP from below `_cgemvt_cfg`: the config knob's default is `NC + (HALF ? 100 : 0)`, so both
# consts must exist before it. Julia consts are load-ordered — the earlier arrangement referenced
# `_CGEMVT_HALF` ~45 lines before its definition.
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4`
const _CGEMVT_HALF = @load_preference("cgemvt_half", _vwidth(Float64) == 4)::Bool
# Once A spills L2 (n≳768), gemvT/C is bandwidth-bound, not FMA-latency-bound (measured Zen3: n≥1024
# both PB & OB run at L3/DRAM bandwidth, PB only ~92-94% of OB's). Same +192B A-stream prefetch that
# fixed the gemvN ri valley saturates it here. AVX2-gated (AVX-512 gemvT already gates); Preferences knob.
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4`
const _CGEMVT_PF = @load_preference("cgemvt_pf", _vwidth(Float64) == 4)::Bool
# ── gemv-T/C column-block CONFIG: (NC, HALF) as ONE Measure knob ────────────────────────────────────
# Encoding: `NC + (HALF ? 100 : 0)`. One knob because the two are not independent — HALF halves the
# registers per column, which is exactly what buys a larger NC, so sweeping them separately would test
# combinations the register file cannot hold.
#
# WHY THIS EXISTS. `_CGEMVT_NC = 4` was a bare literal whose comment said "swept per box" — a req#8b
# violation with no Derive formula and no Measure harness (real gemv-T has `_gemvt_nc`; the complex path
# never got one). It is also measurably wrong: disassembling AOCL 2026-08-07 shows `zgemv` trans routes
# to `bli_zdotxf_zen_int_8_avx512` — a fused dot with FUSING FACTOR 8, i.e. eight concurrent column read
# streams against our four — and the miss is broad rather than a single cell (Zen4 0.963/0.895/0.992 and
# Zen3 0.980/0.945/0.945 at n=512/1024/2048 vs AOCL), which is the signature of a stream-count deficit
# rather than one bad size. AOCL uses no prefetch and no non-temporal stores anywhere in that path
# (verified: 64 vfmadd231pd, 28 vpermilpd, zero prefetch*/movnt*), so stream count is what is left.
#
# CANDIDATES ARE DERIVED FROM THE REGISTER FILE, not enumerated by hand. Each column holds p and q
# accumulators of `Vec{lanes}` with lanes = HALF ? W : 2W, and a `Vec{lanes}` is `lanes*sizeof(T) /
# _SIMD_BYTES` native registers — 1 when HALF, 2 when not. Plus xc and xcs at the same width, plus a
# few for A-loads and addresses:
#     regs(NC, HALF) = (2*NC + 2) * (HALF ? 1 : 2) + reserve
# AVX-512 (_NVREG=32): (4,wide)=20+r, (8,half)=18+r, (4,half)=10+r  → all three fit.
# AVX2    (_NVREG=16): (4,half)=10+r, (2,wide)=12+r fit; (8,half)=18+r does NOT.
# Tier: MEASURE — stream count is the `_ger_np` class (port/prefetcher-dependent, sign-inverts across
# µarchs), so it cannot be Derived; only the BOUNDS are derived, which is what req#8b asks for.
@inline _cgemvt_regs(nc::Int, half::Bool) = (2 * nc + 2) * (half ? 1 : 2) + 6
_cgemvt_fits(nc::Int, half::Bool) = _cgemvt_regs(nc, half) <= _NVREG
# Incumbent for the L2-RESIDENT regime = today's shipped behaviour, so a tie keeps what ships.
const _CGEMVT_CFG_DEFAULT = _CGEMVT_NC + (_CGEMVT_HALF ? 100 : 0)
# Incumbent for the PAST-L2 regime = DERIVED: the most concurrent column streams the register file can
# hold in the narrow layout. Physical criterion — past L2 the loop is bandwidth/MLP-bound, so streams
# are the resource, and the narrow layout is what makes them affordable. AVX-512 → 8 (matching AOCL's
# fused zdotxf factor of 8, arrived at independently from the register budget), AVX2 → 4.
#
# ⚠ WHY THE INCUMBENT MOVED HERE INSTEAD OF LEAVING IT TO THE DUEL. Measured 2026-08-07: with (4,wide)
# as incumbent the duel resolved 108/4/108/4/108/4/108/4 across eight fresh processes — a systematic
# alternation, not noise — while the GATE says (8,half) is decisively right past L2 on this box
# (n=512 0.955→1.006, n=1024 0.912→1.017 when forced). Shipping a coin flip between a passing and a
# missing kernel is the exact failure the duel rule exists to prevent, so the derived value becomes the
# incumbent and ties go to it. The knob REMAINS Measure tier: a box whose optimum really is fewer
# streams can still displace it, but must now clear the supermajority AND the regret bound to do so.
# ⚠ This used to read "Zen5 resolves `_ger_np()` = 1, so this is not hypothetical". That was FALSE and
# is the reason the example is gone rather than updated: Zen5 had an untracked
# `bench/LocalPreferences.toml` pinning `ger_panel_np = 1`, so the auto-measure never ran there. With
# the pin removed it resolves to **8** (2026-08-09). No box on the fleet is known to want 1.
const _CGEMVT_CFG_BIG = (
    n = _cgemvt_fits(8, true) ? 8 : _cgemvt_fits(4, true) ? 4 : 2;
    n + 100
)
# DERIVE (2026-08-19): the duel is GONE. `_CGEMVT_CFG_BIG` above is already a complete derivation over
# `_NVREG`, and it reproduces what the duel actually resolved on every box we have — Zen3 (_NVREG=16)
# fits (4,half) => 104, measured 104 in 6/6 fresh processes; Zen4 (_NVREG=32) fits (8,half) =>
# 108, measured 108 in 8/8. The duel could therefore only ever agree with the formula or coin-flip away
# from it, and the comment above already records it alternating 108/4/108/4/108/4/108/4 across eight
# processes with the old incumbent. A knob whose measurement can only confirm or corrupt its derivation
# is not Measure tier; it is Derive with extra risk. Preference override retained (Pin rung).
# PDM: Derived — follows `_CGEMVT_CFG_BIG`, a formula over `_NVREG`. | tune: n/a
const _CGEMVT_CFG = @load_preference("cgemvt_cfg", _CGEMVT_CFG_BIG)::Int
@inline _cgemvt_cfg() = _CGEMVT_CFG
# PDM: Literal — complex gemv-N panel width, same register argument as _GEMV_NP.
const _CGEMV_NP = 8                                 # column-panel width when A doesn't fit cache
# When A (m×n complex) fits ~L2, sweep all n columns in ONE panel (row-tile mode: A cache-resident, no
# panel/y-restream overhead — faster at small n). Above, width-_CGEMV_NP panels stream A sequentially.
# Threshold keyed to detected L2 (A fits when m·n·sizeof(ComplexF64) ≤ L2) — NOT hardcoded, so Zen3's
# 512 KiB L2 doesn't inherit Zen4's 1 MiB assumption and thrash mid-n (one-panel row-tile re-reads A).
# PDM: Derived — L2/16: the m*n threshold where a resident panel stops beating a stream. | tune: n/a
const _CGEMV_RB = @load_preference("cgemv_rb", _L2_BYTES ÷ 16)::Int   # m·n complex threshold for one-panel mode
# AVX2 complex gemvN: OpenBLAS-structure kernel (Fable-decomposed 2026-07-06). The mid-n valley (n=1024
# 0.735) was NOT the shuffle (kb hypothesis, refuted by measurement) nor memory (PB's access streams at
# the L3 ceiling) — it was the per-(row-tile×column) α·x scalar work stealing FMA-port slots + the two
# serial muladds/column forming an 8-cyc loop-carried chain. Fix: NC columns OUTER, rows inner, FRESH
# Pv/Qv accumulators each row-iter (the y-RMW breaks all dep chains), α folded ONCE per column into the
# hoisted x-broadcast (cr,ci = α·x[jj] — NC mults/panel, amortized over m rows, not per row-tile), and a
# +192 B prefetch on each A stream. Measured Zen3: n=1024 0.735→1.03, sweep 1.00–1.24× OB. Only 2
# shuffles/row-iter (on Q, off the FMA ports). AVX2 only; AVX-512 keeps the row-tile path (already gates).
# PDM: Literal — 4 columns per panel, matching what OpenBLAS uses; not swept independently. | tune: candidate
const _CGEMVN_NC = @load_preference("cgemvn_nc", 4)::Int             # columns per panel (OB uses 4)
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4`
const _CGEMVN_PF = @load_preference("cgemvn_pf", _vwidth(Float64) == 4)::Bool  # A-stream prefetch (AVX2)
# THE SAME BODY SERVES THE DUAL gemv-N (docs/src/dual_l2.md §2.1): `ALG` is the multiply-rule tag. Per column
# the hoisted scalar α·x[j] is complex `(αr·xr − αi·xi, αr·xi + αi·xr)` and dual `(αv·xv, αv·xp + αp·xv)` — the
# dropped term is ε². In the loop `Pv = Σ a·cr` already lands both `a_v·c_v` (value lane) and `a_p·c_v` (partial
# lane); the remaining `a_v·c_p` sits on the EVEN lane of `Qv = Σ a·ci` and must reach the ODD lane with the even
# lane receiving nothing. Complex does that with the swap + sign fold; dual uses `_pair_oddsel` — a two-source
# shuffle against a zero vector — so no lane is ever multiplied by 0 (an infinite partial in Qv's discarded
# odd lane, `Σ a_p·c_p`, cannot poison the value). One shuffle per row-iteration in both algebras; the
# complex instantiation is the byte-identical body it always was (bench/probes/dual_l23_native.jl).
@inline _gemv_n_ri_panel!(yp::Ptr{T}, Ab::Ptr{T}, ldc::Int, xp::Ptr{T}, jc::Int, m::Int, αr::T, αi::T, nc::Val, pf::Val) where {T} =
    _gemv_n_pair_panel!(Val(:cplx), yp, Ab, ldc, xp, jc, m, αr, αi, nc, pf)
@generated function _gemv_n_pair_panel!(
        ::Val{ALG}, yp::Ptr{T}, Ab::Ptr{T}, ldc::Int, xp::Ptr{T}, jc::Int, m::Int,
        αr::T, αi::T, ::Val{NC}, ::Val{PF}
    ) where {ALG, T, NC, PF}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    # Sign-fold: pre-multiply the ci broadcast by [+1,-1,+1,-1,…] (hoisted, once/column) so the per-row
    # epilogue becomes a plain FADD `(y+Pv)+shuffle(Qv)` instead of `muladd(shuffle(Qv), sgnv, y+Pv)` —
    # drops one FMA-port op per row-iter (the inner loop is FMA-bound). altv[swp[k]]·shuffle folds the
    # sgnv=[-1,+1,…] pattern into Qv; scalar-tail uses lane[1] (=+ci, unaffected). Fable-P2 2026-07-14.
    # Dual needs no sign fold: the odd-lane select below takes Qv's even lanes as they are.
    cplx = ALG === :cplx
    altv = Expr(:tuple, (iseven(l) ? one(T) : -one(T) for l in 0:(2W - 1))...)
    body = cplx ? quote
            altv = $V2($altv)
        end : quote end
    for c in 1:NC                                   # hoist: α·x[jj] once per column, broadcast re/im
        push!(body.args, :($(Symbol(:b, c)) = Ab + (jc + $(c - 1)) * 2 * ldc * $sz))
        push!(body.args, :(xr = unsafe_load(xp, 2 * (jc + $(c - 1)) + 1); xi = unsafe_load(xp, 2 * (jc + $(c - 1)) + 2)))
        push!(body.args, :($(Symbol(:cr, c)) = $V2($(cplx ? :(αr * xr - αi * xi) : :(αr * xr)))))
        push!(
            body.args, cplx ? :($(Symbol(:ci, c)) = $V2(αr * xi + αi * xr) * altv) :   # sign-folded ci broadcast
                :($(Symbol(:ci, c)) = $V2(αr * xi + αi * xr))
        )
    end
    inner = quote
        off = i * 2 * $sz
    end
    for c in 1:NC
        av = Symbol(:av, c)
        push!(inner.args, :($av = vload($V2, $(Symbol(:b, c)) + off)))
        PF && push!(inner.args, :(_prefetch($(Symbol(:b, c)) + off + $(3 * 2W * sz))))   # +2W complex (192 B @W=4)
        if c == 1
            push!(inner.args, :(Pv = $av * cr1; Qv = $av * ci1))     # FRESH accumulators (break dep chains)
        else
            push!(inner.args, :(Pv = muladd($av, $(Symbol(:cr, c)), Pv)))
            push!(inner.args, :(Qv = muladd($av, $(Symbol(:ci, c)), Qv)))
        end
    end
    push!(inner.args, :(yv = vload($V2, yp + off)))
    push!(inner.args, :(yv = (yv + Pv) + $(_pair_oddsel(ALG, V2, 2W, :Qv))))   # cplx: sign pre-folded into Qv
    push!(inner.args, :(vstore(yv, yp + off)))
    # Masked row tail: ONE predicated iteration replaces the per-row scalar loop over the `m % W`
    # remaining complex rows. Same defect and same fix as `_gemv_tc_block_cmplx!` — the scalar tail
    # ran ~5-6x worse per row than the SIMD body, so every m not a multiple of W lost 15-22%.
    # y is read-modify-write here, so the tail needs a masked LOAD and a masked STORE: inactive lanes
    # are never read and never written, which also keeps the store inside the array (no OOB).
    # Lane l (1-based) carries complex element (l+1)>>1; predicate is `<= (m - i)` remaining elements.
    # Generation-time literal, not an `ntuple` closure in the quote (that breaks @generated purity).
    # ...at HALF the main vector's width, because a masked iteration costs its ISSUE SLOT rather than
    # its live lanes (kb `pureblas-tail-cost-is-the-issue-slot`): a full-width masked tail costs a whole
    # main iteration no matter how few rows survive the mask. Looping at half width costs half that and
    # is never worse — a remainder of W-1 takes at most 2 half-steps, the same slots as 1 full one.
    HW = W; VH = Vec{HW, T}; hstep = max(1, W ÷ 2)              # VH holds W/2 complex (half of V2's W)
    hswp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(HW - 1))...)
    hclane = Expr(:tuple, ((l + 1) >> 1 for l in 1:HW)...)
    haltv = Expr(:tuple, (iseven(l) ? one(T) : -one(T) for l in 0:(HW - 1))...)
    tail = quote
        msk = Vec($hclane) <= (m - i)
        off = i * 2 * $sz
    end
    cplx && push!(tail.args, :(haltv = $VH($haltv)))
    for c in 1:NC
        av = Symbol(:av, c)
        push!(tail.args, :($av = vload($VH, $(Symbol(:b, c)) + off, msk)))
        # cr/ci are broadcasts of ONE scalar each; ci is already sign-folded by altv, whose lane 1 is
        # +1, so ci[1] recovers the raw scalar and the half-width fold is a fresh multiply by haltv.
        crh = :($VH($(Symbol(:cr, c))[1])); cih = cplx ? :($VH($(Symbol(:ci, c))[1]) * haltv) : :($VH($(Symbol(:ci, c))[1]))
        if c == 1
            push!(tail.args, :(Pv = $av * $crh; Qv = $av * $cih))
        else
            push!(tail.args, :(Pv = muladd($av, $crh, Pv)))
            push!(tail.args, :(Qv = muladd($av, $cih, Qv)))
        end
    end
    push!(tail.args, :(yv = vload($VH, yp + off, msk)))
    push!(tail.args, :(yv = (yv + Pv) + $(_pair_oddsel(ALG, VH, HW, :Qv))))
    push!(tail.args, :(vstore(yv, yp + off, msk)))
    push!(body.args, :(i = 0))
    push!(
        body.args, :(
            while i + $W <= m
                $inner; i += $W
            end
        )
    )
    push!(
        body.args, :(
            while i < m
                $tail; i += $hstep
            end
        )
    )
    push!(body.args, :(return nothing))
    return body
end
# NC IS A MEMORY-LEVEL-PARALLELISM KNOB, and it was a bare literal (`4`, justified by "OB uses 4" —
# OpenBLAS's choice for OpenBLAS's kernel is not a derivation for ours). NC is how many A-column streams
# run concurrently: while A is cache-resident there is no fill latency to hide and a wide panel only
# costs register pressure and y-restreaming, but once A outgrows the caches more concurrent streams keep
# more misses outstanding. So the optimum RISES with A's residency, and one constant is wrong at one end.
#
# Measured 2026-08-06, both boxes freq-locked, in plots.jl's own `_L2REP` regime, 3 rotated rounds with
# the anchor arm duplicated as the run's noise floor (0.05-1.4%). Ratios vs the shipping NC=4:
#   Zen4 (W=8, L2=1 MB, L3=16 MB)          Zen3 (W=4, L2=512 KB)
#    n     A     A/L2   4     8    12   16      n     A    A/L2   2     4     6     8
#   256  1.0MB    1   1.000 0.924 0.743 0.576  256  1.0MB   2  0.852 1.000 0.995 0.946
#   512  4.2MB    4   0.999 1.076 0.972 0.845  512  4.2MB   8  0.870 0.993 1.029 0.878
#  1024 16.8MB   16   0.980 1.090 1.132 1.080 1024 16.8MB  32  0.827 0.980 1.032 0.880
#  2048 67.1MB   64   0.996 1.034 1.058 0.930 2048 67.1MB 128  0.787 0.988 1.036 0.930
#
# WHY MEASURE AND NOT DERIVE. The tier SHAPE is shared — NC rises with A/L2 and saturates at 3W/2, and
# 2W is worse than the shipping value on both boxes, which is what bounds the candidate set above. But
# the values are NOT: at A ≈ L2 Zen4 wants W/2 while the same rule gives Zen3 W/2 = 2, which measures
# 0.852 there — a 15% regression. A residency formula fitted to Zen4 mispredicts a box we own, which is
# precisely req#8b's tell for Measure tier. Only the LARGE-A tier is common ground: both boxes put the
# optimum at 3W/2 once A > L3/2, and both put it above the shipping value.
#
# Above L3/2 the value comes from the DERIVED candidate set {W, 3W/2}. Between 2·L2 and L3/2 the panel
# is W columns wide where W exceeds `_CGEMVN_NC` (see `_gemv_n_ri_cmplx!`): that is NC = 8 on Zen4 and
# leaves Zen3, where W equals `_CGEMVN_NC`, on the shipping panel. Up to 2·L2 every host keeps
# `_CGEMVN_NC`.
@inline function _cgemvn_abytes(::Type{T}, m::Int, n::Int) where {T}
    return 2 * m * n * sizeof(T)                    # A is complex: two reals per element
end

# Complex gemvN driver with NC fixed at COMPILE time: β-prescale y, then NC-column panels over full m
# (no m-blocking — full-m column streams prefetch best; tall y-beyond-L2 shapes stay on the row-tile
# path via the caller). NC is a `Val` rather than an Int so the @generated panel specializes per
# candidate; a runtime `Val(nc)` would dispatch dynamically on every panel, and the tuner below needs to
# call this at each candidate anyway.
# Generic over the PAIR type `P` (Complex{T} or Dual{Tag,T,1}): the drivers read the scalar parts through
# `_parts` and tag the kernels with `_palg(P)`; the complex instantiation is unchanged (gate: dual_l23_native.jl).
function _gemv_n_ri_run!(
        m::Int, n::Int, α::P, A, x, y, β::P, ::Val{B0}, ::Val{NC}, ::Val{PF}
    ) where {P, B0, NC, PF}
    T = _pairvT(P); sz = sizeof(T); αr, αi = _parts(α)
    # y is restreamed once per NC-column panel (n/NC times) → block m so the y-block fits ~½ L2 for tall
    # shapes; square mid-n (16m ≤ ½L2) runs one block (NB=m), which measured fastest (prefetch continuity).
    NB = (2 * m * sz <= _L2_BYTES ÷ 2) ? m : max(NC, (_L2_BYTES ÷ 2) ÷ (2 * sz))
    GC.@preserve A x y begin
        Ap = Ptr{T}(pointer(A)); yp = Ptr{T}(_ptr(y)); xp = Ptr{T}(_ptr(x)); ldc = stride(A, 2)
        if B0
            @inbounds for i in 1:(2m)
                unsafe_store!(yp, zero(T), i)
            end
        elseif !_exactone(β)
            βr, βi = _parts(β)
            _scal_pair_simd!(_palg(P), m, βr, βi, _ptr(y))   # a Ptr: `_pairreal` has no view/PtrVector method
        end
        i0 = 0
        while i0 < m
            mb = min(NB, m - i0); ypb = yp + i0 * 2 * sz; Apb = Ap + i0 * 2 * sz
            jc = 0
            while jc + NC <= n
                _gemv_n_pair_panel!(_palg(P), ypb, Apb, ldc, xp, jc, mb, αr, αi, Val(NC), Val(PF))
                jc += NC
            end
            while jc < n
                _gemv_n_pair_panel!(_palg(P), ypb, Apb, ldc, xp, jc, mb, αr, αi, Val(1), Val(false))
                jc += 1
            end
            i0 += mb
        end
    end
    return y
end

# NC FOR THE LARGE-A TIER: **DERIVE**, not Measure. This was a Measure-tier OncePerProcess until
# 2026-08-07, and the demotion is the point — the knob never earned that tier, it inherited it by
# analogy to `_ger_np` ("same class"), and its own data says otherwise.
#
# THE LITMUS TEST for Derive-vs-Measure: does the measured optimum SCALE WITH A DETECTED CONST across
# boxes, or does it move while every detected const stays fixed? Scaling means the binding resource is
# core structure, which the ISA/cache consts describe. Moving at fixed consts means the resource is
# outside the detected set (memory latency, prefetcher depth, store-buffer drain) and no formula over
# that set can reproduce it without a family branch — a per-µarch literal in disguise, which req#8b
# bans. Measured winners for this knob, in the regime it governs (A > L3/2), square operands:
#     Zen4 (W=8):  12   = 3W/2      [n=1024 1.132 and n=2048 1.058 vs shipping; gate 0.849 -> 0.989]
#     Zen3 (W=4):   6   = 3W/2      [n=1024 1.032, n=2048 1.036 vs shipping]
# The SAME formula on both, and the value tracks W — the signature of a core-structure bound. Note it
# is specifically NOT the memory-level-parallelism story I first assumed: MAB/LFB counts do not double
# when AVX-512 is enabled, so an MLP-bound optimum would not track W at all.
#
# WHY 3W/2 AND NOT 2W: 2W was measured WORSE than the shipping value on both boxes (Zen4 0.930 at
# n=2048, Zen3 0.930 at n=2048) — each column holds a cr/ci broadcast pair alongside the Pv/Qv
# accumulators, so past 3W/2 the panel spills. That is the register-file bound, and it is why the
# candidate set was derived from W in the first place.
#
# WHAT THIS DELETES, all of it pure benefit: the OncePerProcess (so no first-call benchmark inside a
# library, no @noalloc hazard on the paths that reach this, no pin required for the trim build), the
# duel, and the nondeterminism that had it resolving 8/12/8/8 across fresh processes before the duel
# and 12 after. A derived const is deterministic by construction and const-folds.
#
# ⚠ ZEN5 IS PREDICTED, NOT MEASURED (W=8 ⇒ 12). req#8b(b) requires a derived formula to reproduce the
# fleet's measured optima before it is trusted to extrapolate, and Zen5 has not been run for
# this knob. Acceptance test, to run freq-locked with plots.jl methodology and `arms=pb`: zgemvN square
# at A≈L3 and A≈4×L3, Val(8) vs Val(12) arms of `_gemv_n_ri_run!`, median estimator. If Zen5 prefers 8,
# that is the req#8b tell and this goes back to Measure — the Preference below is the escape hatch
# meanwhile.
# PDM: Derived — formula over detected consts: `3 * _vwidth(Float64) ÷ 2`
const _CGEMVN_NC_BIG = @load_preference("cgemvn_nc_big", 3 * _vwidth(Float64) ÷ 2)::Int
@inline _cgemvn_nc_big() = _CGEMVN_NC_BIG

# The shipping panel, with NO reference to the measured knob. Internal BLAS-2 callers use THIS, not the
# tier-selecting entry below — see the @noalloc note there.
@inline function _gemv_n_ri_ship!(m::Int, n::Int, α::P, A, x, y, β::P, ::Val{B0}) where {P, B0}
    return _CGEMVN_PF ?
        _gemv_n_ri_run!(m, n, α, A, x, y, β, Val(B0), Val(_CGEMVN_NC), Val(true)) :
        _gemv_n_ri_run!(m, n, α, A, x, y, β, Val(B0), Val(_CGEMVN_NC), Val(false))
end

# ⚠ THE MEASURED KNOB LIVES HERE AND NOWHERE UPSTREAM OF A @noalloc CONTRACT. `Base.OncePerProcess`'s
# first-call init allocates (`jl_set_precompile_field_replace`), and `@test_noalloc` is an ALL-PATHS
# static proof — it does not care that a branch is dynamically unreachable. `trmv!`/`trsv!` carry that
# contract and reach the complex gemvN kernel through `_tri_scat_cmplx!`, so routing them through this
# function put 72 allocation sites into their proof and failed StrictMode. Same class as the axpy
# OncePerProcess that had to leave the BLAS-2 path.
# It is also the right split on the merits, not just to satisfy the checker: the triangular scatter's
# operand is m×NB — a tall-skinny panel — never the large SQUARE regime this knob was measured in, so
# consulting it there would be a probe-regime error even if it were free.
function _gemv_n_ri_cmplx!(m::Int, n::Int, α::P, A, x, y, β::P, ::Val{B0}) where {P, B0}
    T = _pairvT(P)
    # Three tiers by the size of A: up to 2·L2 the shipping panel, up to L3/2 a panel of W columns where W
    # exceeds the shipping width, above L3/2 the measured value. Both boundaries are Derive tier.
    if _cgemvn_abytes(T, m, n) > _L3_BYTES ÷ 2
        nc = _cgemvn_nc_big()
        # `nc` is one of three compile-time-known values, so branch to a specialization rather than
        # building `Val(nc)`. Falling through applies `_CGEMVN_NC` (correct, just not the tier).
        # THE TIER IS LIVE ONLY FOR A Float64 REAL TYPE: `_CGEMVN_NC_BIG` is a formula over
        # `_vwidth(Float64)` and the arms below compare it with `_vwidth(T)`, which is twice that for
        # Float32, so ComplexF32 and Float32 pairs match neither arm and keep the shipping panel at
        # every size. The tier's measurements are Float64 ones.
        if nc == 3 * _vwidth(T) ÷ 2
            return _gemv_n_ri_run!(m, n, α, A, x, y, β, Val(B0), Val(3 * _vwidth(T) ÷ 2), Val(false))
        elseif nc == _vwidth(T)
            return _gemv_n_ri_run!(m, n, α, A, x, y, β, Val(B0), Val(_vwidth(T)), Val(false))
        end
    elseif _cgemvn_abytes(T, m, n) > 2 * _L2_BYTES && _CGEMVN_NC < _vwidth(T) == _vwidth(Float64)
        # A streams from L3: a panel of W columns keeps W column streams open, one per lane of the x
        # vector. Only a host whose W exceeds `_CGEMVN_NC` takes this arm, and only for a Float64 real
        # type, which is what is measured. Below 2·L2 the wider panel loses (0.96 at A = 1.5·L2).
        # MEASURED, Zen4 (W = 8, L2 = 1 MB), ComplexF64 square, time at `_CGEMVN_NC` = 4 over time at W:
        #   A (MB)  1.0   1.6   2.0   2.4   3.1   4.0   5.5   7.5   8.0
        #           0.94  0.96  1.02  1.04  1.09  1.07  1.11  1.10  1.11
        return _gemv_n_ri_run!(m, n, α, A, x, y, β, Val(B0), Val(_vwidth(T)), Val(false))
    end
    return _gemv_n_ri_ship!(m, n, α, A, x, y, β, Val(B0))
end

# Complex gemv-N panel block: accumulate columns [jc, jc+Peff) of A into MR row-tiles of W complex, RMW

# Complex gemv-N panel block: accumulate columns [jc, jc+Peff) of A into MR row-tiles of W complex, RMW
# into y (y pre-scaled by β by the driver). Interleaved Vec{2W} accumulators; per column cⱼ=α·x[j],
# c += A·cr + swap(A)·[−ci,ci] (swap-pairs complex multiply). Panel loop reads each A-column sequentially.
# NOTE (AVX2): Vec{2W} legalizes to 2 regs (MR small); still ~0.5–0.7 on AVX2 — gemvN there is
# shuffle/throughput-bound, an AVX2 TUNING residual (the fma/muladd primitives suffice; a split-Vec{W}
# variant measured worse). Gates AVX-512 (Vec{2W}=1 reg). See ROADMAP M5.
@generated function _gemv_n_block_cmplx!(
        yb::Ptr{T}, Ab::Ptr{T}, ldc::Int, xp::Ptr{T}, jc::Int, Peff::Int,
        αr::T, αi::T, ::Val{MR}
    ) where {T, MR}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    body = quote end
    for v in 1:MR
        push!(body.args, :($(Symbol(:c, v)) = vload($V2, yb + $((v - 1) * 2W * sz))))
    end
    inner = quote end
    push!(inner.args, :(jj = jc + cc))
    push!(inner.args, :(xr = unsafe_load(xp, 2jj + 1); xi = unsafe_load(xp, 2jj + 2)))
    push!(inner.args, :(cr = αr * xr - αi * xi; ci = αr * xi + αi * xr))                # cⱼ = α·x[jj]
    push!(inner.args, :(crv = $V2(cr)))
    push!(inner.args, :(csgn = $V2($(Expr(:tuple, (iseven(l) ? :(-ci) : :ci for l in 0:(2W - 1))...)))))
    for v in 1:MR
        av = Symbol(:av, v)
        push!(inner.args, :($av = vload($V2, Ab + ($((v - 1) * 2W) + jj * 2 * ldc) * $sz)))
        push!(inner.args, :($(Symbol(:c, v)) = muladd($av, crv, $(Symbol(:c, v)))))
        push!(inner.args, :($(Symbol(:c, v)) = muladd(shufflevector($av, Val($swp)), csgn, $(Symbol(:c, v)))))
    end
    push!(
        body.args, :(
            for cc in 0:(Peff - 1)
                $inner
            end
        )
    )
    for v in 1:MR
        push!(body.args, :(vstore($(Symbol(:c, v)), yb + $((v - 1) * 2W * sz))))
    end
    push!(body.args, :(return nothing))
    return body
end

# Driver: pre-scale y by β once, then column-panels × row-tiles accumulate (RMW y). W-remainder blocks
# (Val(1)) + scalar tail per panel handle m not a multiple of MR·W.
# No BLAS entry calls this driver: complex gemv-N runs `_gemv_n_ri_cmplx!`, and hemv runs
# `_hemv_rect_cmplx!` and `_hemv_col_cmplx!`.
function _gemv_n_cmplx!(
        m::Int, n::Int, α::Complex{T}, A, x, y, β::Complex{T}, ::Val{B0},
        ::Val{MR} = Val(_CGEMV_MR)
    ) where {T <: BlasReal, B0, MR}
    W = _vwidth(T); mr = MR * W; sz = sizeof(T); αr = real(α); αi = imag(α)
    GC.@preserve A x y begin
        Ap = Ptr{T}(pointer(A)); yp = Ptr{T}(_ptr(y)); xp = Ptr{T}(_ptr(x)); ldc = stride(A, 2)
        if B0
            @inbounds for i in 1:(2m)
                unsafe_store!(yp, zero(T), i)
            end       # y := 0
        elseif !_exactone(β)
            _scal_cmplx_simd!(m, real(β), imag(β), y)                           # y := β·y
        end
        np = m * n <= _CGEMV_RB ? n : _CGEMV_NP     # one wide panel if A fits cache, else stream
        jc = 0
        while jc < n
            Peff = min(np, n - jc)
            i0 = 0
            while i0 + mr <= m
                _gemv_n_block_cmplx!(yp + i0 * 2 * sz, Ap + i0 * 2 * sz, ldc, xp, jc, Peff, αr, αi, Val(MR)); i0 += mr
            end
            while i0 + W <= m
                _gemv_n_block_cmplx!(yp + i0 * 2 * sz, Ap + i0 * 2 * sz, ldc, xp, jc, Peff, αr, αi, Val(1)); i0 += W
            end
            @inbounds for i in (i0 + 1):m                                       # scalar tail (< W rows)
                s = zero(Complex{T})
                for cc in 0:(Peff - 1)
                    s += A[i, jc + cc + 1] * x[jc + cc + 1]
                end
                y[i] += α * s
            end
            jc += Peff
        end
    end
    return y
end

# Complex gemv trans='T'/'C': y[j] := β·y[j] + α·Σ_i (CJ ? conj(A[i,j]) : A[i,j])·x[i]. Each output is
# one complex dot of A's (contiguous) column j with x — reuses the L1 _dot_cmplx_simd kernel directly.
# One column-block of gemv-T/C: NC columns share each x W-chunk AND its swap (1 shuffle feeds NC cols),
# and x is streamed once per block instead of re-read per column. Reduction mirrors _dot_cmplx_simd.
# HALF: accumulate in the native-ymm Vec{W} (1 reg) rather than Vec{2W} (2 regs). Large-n gemvT/C is
# bandwidth/MLP-bound (measured Zen3: n≥1024 both PB & OB run at L3/DRAM bw); Vec{2W} at NC=2 already
# eats all 16 ymm, capping concurrent column streams at 2. Vec{W} at NC=4 → 4 independent streams (OB's
# AVX2 blocking) → more memory-level parallelism → saturates bw. Full-width kept for AVX-512 (32 regs).
# THE SAME BODY SERVES THE DUAL gemv-T (docs/src/dual_l2.md §2.2): the loop is algebra-agnostic (p = Σ a·x,
# q = Σ a·swap(x)) and only the fold is per-algebra, exactly as `_dot_pair_simd` — :dual takes value = pf[1]
# (the pf[2] = Σ a_p·x_p lane is ε² and is not touched) and partial = qf[1] + qf[2]; CJ is ignored (conj is the
# identity on a Real). `P` is the pair type; its real type is `fieldtype(P, 1)` at generation time (no
# extension method may be called inside a generator). The complex instantiation is byte-identical.
@inline _gemv_tc_block_cmplx!(yp::Ptr{Complex{T}}, Ab::Ptr{Complex{T}}, lda::Int, xp::Ptr{Complex{T}}, m::Int, α::Complex{T}, β::Complex{T}, z::Bool, nc::Val, cj::Val, half::Val = Val(false)) where {T} =
    _gemv_tc_pair_block!(Val(:cplx), yp, Ab, lda, xp, m, α, β, z, nc, cj, half)
@inline @generated function _gemv_tc_pair_block!(
        ::Val{ALG}, yp::Ptr{P}, Ab::Ptr{P}, lda::Int,
        xp::Ptr{P}, m::Int, α::P, β::P, z::Bool,
        ::Val{NC}, ::Val{CJ}, ::Val{HALF}
    ) where {ALG, P, NC, CJ, HALF}
    T = fieldtype(P, 1)
    W = _vwidth(T); lanes = HALF ? W : 2W; cstep = lanes ÷ 2; V2 = Vec{lanes, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(lanes - 1))...)
    body = quote
        xr = Ptr{$T}(xp); Ar = Ptr{$T}(Ab)
    end
    for c in 1:NC
        push!(body.args, :($(Symbol(:p, c)) = zero($V2); $(Symbol(:q, c)) = zero($V2)))
    end
    main = quote
        xc = vload($V2, xr + i * 2 * $sz); xcs = shufflevector(xc, Val($swp))
    end
    for c in 1:NC
        av = Symbol(:av, c)
        push!(main.args, :($av = vload($V2, Ar + (i + $(c - 1) * lda) * 2 * $sz)))
        _CGEMVT_PF && push!(main.args, :(_prefetch(Ar + (i + $(c - 1) * lda) * 2 * $sz + $(3 * lanes * sz))))
        push!(main.args, :($(Symbol(:p, c)) = muladd($av, xc, $(Symbol(:p, c)))))
        push!(main.args, :($(Symbol(:q, c)) = muladd($av, xcs, $(Symbol(:q, c)))))
    end
    push!(
        body.args, :(
            nfull = m - rem(m, $cstep); i = 0; @inbounds while i < nfull
                $main; i += $cstep
            end
        )
    )
    # Masked tail: ONE predicated vector iteration, accumulated into the SAME p/q registers as the
    # main loop, so it must run BEFORE the fold below. It replaces a per-row scalar loop that walked
    # `rem(m, cstep)` rows doing NC scalar FMA pairs each. That tail was ~5-6x worse per row than the
    # SIMD body, so on Zen4 (cstep=8) every m not a multiple of 8 lost 15-22%: measured zgemvT
    # 73.1 GB/s at m=96 vs 61.3 at m=100 — a 4-row remainder costing 20% of total runtime.
    # Interleaved complex: real lane l (1-based) carries complex element (l+1)>>1, so the lane-index
    # vector is [1,1,2,2,…] and the predicate is `<= (m - i)` remaining COMPLEX elements. Built as a
    # generation-time literal, NOT an `ntuple` closure inside the quote — that breaks @generated purity.
    # It stays at FULL width here, unlike `_gemv_n_ri_panel!`'s half-width tail. Half width would cost
    # half the issue slots (kb `pureblas-tail-cost-is-the-issue-slot`) and predicted +3.8% at m=100, but
    # this kernel holds 2·NC live full-width accumulators and a half-width tail needs 2·NC MORE. That
    # spilled the main loop: measured -8% at EVERY size, aligned ones included where the tail never runs
    # (m=128 75.7 -> 69.8 GB/s, m=96 73.2 -> 67.1). Reverted 2026-08-25. The full-width masked tail adds
    # no registers and no extra fold. FALSIFIED — do not re-try half width here without shrinking NC.
    clane = Expr(:tuple, ((l + 1) >> 1 for l in 1:lanes)...)
    mtail = quote
        msk = Vec($clane) <= (m - i)
        xc = vload($V2, xr + i * 2 * $sz, msk); xcs = shufflevector(xc, Val($swp))
    end
    for c in 1:NC
        av = Symbol(:av, c)
        push!(mtail.args, :($av = vload($V2, Ar + (i + $(c - 1) * lda) * 2 * $sz, msk)))
        push!(mtail.args, :($(Symbol(:p, c)) = muladd($av, xc, $(Symbol(:p, c)))))
        push!(mtail.args, :($(Symbol(:q, c)) = muladd($av, xcs, $(Symbol(:q, c)))))
    end
    push!(
        body.args, :(
            @inbounds if i < m
                $mtail
            end
        )
    )
    for c in 1:NC
        pf = Symbol(:pf, c); qf = Symbol(:qf, c)   # unique names — must NOT collide with accumulators p$c/q$c
        push!(
            body.args, quote
                $pf = _fold2_cmplx($(Symbol(:p, c)))   # [Σ ar·xr, Σ ai·xi]  (parity-preserving fold; see gemm.jl)
                $qf = _fold2_cmplx($(Symbol(:q, c)))   # [Σ ar·xi, Σ ai·xr]
                $(Symbol(:sr, c)) = $(ALG === :cplx ? :($pf[1] + $(CJ ? :($pf[2]) : :(-$pf[2]))) : :($pf[1]))
                $(Symbol(:si, c)) = $(ALG === :cplx ? :($qf[1] + $(CJ ? :(-$qf[2]) : :($qf[2]))) : :($qf[1] + $qf[2]))
            end
        )
    end
    for c in 1:NC
        push!(
            body.args, quote
                s = _mkpair($P, $(Symbol(:sr, c)), $(Symbol(:si, c)))
                yj = unsafe_load(yp, $c)
                unsafe_store!(yp, z ? α * s : muladd(β, yj, α * s), $c)
            end
        )
    end
    push!(body.args, :(return nothing))
    return body
end

# Knob-free runner: (NC, HALF) arrive as compile-time `Val`s so the block kernel specializes and the
# hot loop carries no dynamic dispatch. The measure harness calls this directly with each candidate.
# One column dot in the pair type: complex returns Complex, dual returns the bare (value, partial) pair — so
# the wrap is per algebra. Generic over `P` (Complex{T} or Dual{Tag,T,1}); the complex driver code is unchanged.
@inline _pair_coldot(::Type{Complex{T}}, m::Int, ap, xp, ::Val{CJ}) where {T, CJ} = _dot_cmplx_simd(m, ap, xp, T, Val(CJ))
@inline _pair_coldot(::Type{P}, m::Int, ap, xp, ::Val{CJ}) where {P, CJ} =
    _mkpair(P, _dot_pair_simd(Val(:dual), m, ap, xp, _pairvT(P), Val(false))...)
function _gemv_tc_run!(
        m::Int, n::Int, α::P, A, x, β::P, y, ::Val{CJ}, ::Val{NC}, ::Val{HALF}
    ) where {P, CJ, NC, HALF}
    z = _exactzero(β); csz = sizeof(P)
    GC.@preserve A x y begin
        Ap = pointer(A); lda = stride(A, 2); xp = _ptr(x); yp = _ptr(y)
        j = 0
        while j + NC <= n                                         # NC-column blocks (shared x + swap)
            _gemv_tc_pair_block!(_palg(P), yp + j * csz, Ap + j * lda * csz, lda, xp, m, α, β, z, Val(NC), Val(CJ), Val(HALF))
            j += NC
        end
        @inbounds while j < n                                     # remainder columns: per-column dot
            colp = Ap + j * lda * csz
            s = _pair_coldot(P, m, colp, xp, Val(CJ))
            yj = _ld(y, j + 1); _st!(y, j + 1, (z ? zero(yj) : β * yj) + α * s)   # y may be a raw Ptr (C-ABI)
            j += 1
        end
    end
    return y
end

# Static ladder: the resolved (NC, HALF) config → compile-time `Val`s. One branch, each arm statically
# dispatched, so the public complex gemv path stays allocation-free and StrictMode-clean (a dynamic
# `Val(nc)` here would reintroduce the runtime dispatch that has broken the @typestable contract twice).
# Arms the register file cannot hold on this ISA const-fold away.
@inline function _gemv_tc_cmplx!(
        m::Int, n::Int, α::P, A, x, β::P, y, ::Val{CJ}
    ) where {P, CJ}
    T = _pairvT(P)
    # ⚠ THE OPTIMUM IS SIZE-DEPENDENT, SO THE RESIDENCY SPLIT IS PART OF THE KNOB — one global config is
    # measurably wrong at one end or the other. Measured 2026-08-07 on Zen4, freq-locked, all arms
    # SAME-RUN, forced via PUREBLAS_FORCE_cgemvt_cfg, vs AOCL:
    #     n      A vs L2      NC=4 wide      NC=8 half
    #     64     ≪ L2         1.007          0.986
    #     128    ≪ L2         0.998          0.985
    #     256    = L2         1.148          1.037
    #     512    4×L2         0.955 MISS     1.006 PASS
    #     1024   16×L2        0.912 MISS     1.017 PASS
    #     2048   ≫ L2         1.004          1.004
    # The crossover sits exactly where A stops fitting L2, which is the physical story this file already
    # told: while A is L2-resident the loop is FMA-latency-bound and wants fewer, wider accumulators;
    # once A streams from L3/DRAM it is bandwidth/MLP-bound and wants more concurrent column streams
    # (AOCL's fused zdotxf runs 8 — see the `_cgemvt_cfg` note). Shipping NC=8 everywhere would have
    # traded two mid-band misses for two small-n ones.
    # DERIVE tier: the SPLIT is a residency criterion over `_L2_BYTES`; only the past-L2 arm is Measured.
    if m * n * sizeof(P) <= _L2_BYTES
        # WIDTH IS AN ISSUE-SLOT MINIMISATION, and it is DERIVE tier: no literal, just the detected
        # step. A masked tail costs a whole iteration regardless of how few rows survive the mask
        # (kb `pureblas-tail-cost-is-the-issue-slot`), so the two arms cost
        #     full: ceil(m/cstep)          half: ceil(m/(cstep/2)) / 2
        # and half strictly wins exactly when the remainder is at most half a step — it absorbs the
        # tail in a half-price iteration instead of a full-price one. Ties go to full, which has the
        # longer loop body and fewer iterations of overhead. Measured Zen4 (ratio half/full,
        # NC=4, freq-locked): m=50 1.039/1.065, m=100 1.036/1.078 (T/C) where the rule picks half;
        # m=128 0.992/1.008, m=256 0.995/1.024 where it picks full. Above L2 the residency ladder
        # below owns the choice and this does not apply.
        cstep = (_CGEMVT_HALF ? _vwidth(T) : 2 * _vwidth(T)) ÷ 2
        r = rem(m, cstep)
        if !_CGEMVT_HALF && !iszero(r) && 2r <= cstep
            return _gemv_tc_run!(m, n, α, A, x, β, y, Val(CJ), Val(_CGEMVT_NC), Val(true))
        end
        return _gemv_tc_run!(m, n, α, A, x, β, y, Val(CJ), Val(_CGEMVT_NC), Val(_CGEMVT_HALF))
    end
    cfg = _cgemvt_cfg()
    # NO `Val(_GEMVT_U)`/`Val(_GEMVT_PF)` HERE. Those are the m-unroll and A-prefetch knobs of the REAL
    # blocked kernel `_gemv_t_block!`; the complex block kernel `_gemv_tc_block_cmplx!` takes only
    # (NC, CJ, HALF) and there has never been a `_gemv_tc_run!` method that accepts them. Passing them
    # was a MethodError, not a slow path: `cfa09a4` appended U to these two complex call sites while
    # adding it to the real kernel, and `a411e57` appended PF on top. It stayed latent because it needs
    # all three of complex trans='T'/'C', A larger than L2, AND the OncePerProcess tuner landing on cfg
    # 108/104 -- so it fires per machine and per process, and the 2026-08-12 Zen4 sweep is the
    # first thing that hit it (zgemvT/zgemvC dropped out of the cache entirely).
    if _cgemvt_fits(8, true) && cfg == 108
        return _gemv_tc_run!(m, n, α, A, x, β, y, Val(CJ), Val(8), Val(true))    # req8-ok: candidate arm
    elseif cfg == 104
        return _gemv_tc_run!(m, n, α, A, x, β, y, Val(CJ), Val(4), Val(true))    # req8-ok: candidate arm
    elseif cfg == 2
        return _gemv_tc_run!(m, n, α, A, x, β, y, Val(CJ), Val(2), Val(false))   # req8-ok: candidate arm
    end
    return _gemv_tc_run!(m, n, α, A, x, β, y, Val(CJ), Val(_CGEMVT_NC), Val(_CGEMVT_HALF))
end

# A BLAS-float gemv whose only obstacle to the unit-stride kernels is the vector layout: x or y is
# strided (|inc| ≠ 1, negative inc) or a non-contiguous view. inc == 0 is excluded and keeps the scalar
# loop, which is what it has always computed.
@inline function _gemv_pack_ok(A, x, y, incx::Integer, incy::Integer)
    T = eltype(A)
    return T <: BlasFloat && eltype(x) === T && eltype(y) === T && _strided1(A) &&
        !(incx == 1 && _dense1(x) && incy == 1 && _dense1(y)) && !iszero(incx) && !iszero(incy)
end

"""
    _gemv_packed!(trans, cj, m, n, α, A, x, incx, β, y, incy) -> y

gemv through contiguous copies of the strided vectors, the way OpenBLAS's gemv driver handles a
non-unit increment: a strided x is gathered into an arena buffer; a strided y is gathered (only when
β ≠ 0, so β == 0 never reads y), updated by the unit-stride call with the caller's α and β, and
scattered back. A vector that is already contiguous is passed through by pointer. The unit-stride
call sees the same values, extents and β it would see for contiguous operands, so it takes the same
route and produces the same bits, including at every thread count.
"""
@noinline function _gemv_packed!(
        trans::Bool, cj::Bool, m::Int, n::Int, α::Number, A, x, incx::Integer,
        β::Number, y, incy::Integer
    )
    T = eltype(A)
    lx, ly = trans ? (m, n) : (n, m)
    xd = incx == 1 && _dense1(x)
    yd = incy == 1 && _dense1(y)
    # NOTHING ESCAPES: the handles go down into `_copy!` and `_gemv_unit!` and are dropped at block end.
    GC.@preserve x y begin
        @scope arn begin
            xb = borrow!(arn, T, xd ? 0 : lx)
            yb = borrow!(arn, T, yd ? 0 : ly)
            xd || _copy!(lx, x, incx, xb, 1)
            (yd || _exactzero(β)) || _copy!(ly, y, incy, yb, 1)
            xv = xd ? PtrVector{T}(_ptr(x), lx) : xb
            yv = yd ? PtrVector{T}(_ptr(y), ly) : yb
            _gemv_unit!(trans, cj, m, n, α, A, xv, β, yv)
            yd || _copy!(ly, yb, 1, y, incy)
            nothing
        end
    end
    return y
end

# The routes of gemv that need no copy of x or y: α == 0, and the kernels for increments 1 with x and y
# dense. Returns whether one of them computed y.
@inline function _gemv_kernels!(
        trans::Bool, cj::Bool, m::Integer, n::Integer, α::Number, A, x, incx::Integer,
        β::Number, y, incy::Integer
    )
    if !trans
        if _exactzero(α)
            _scale_y!(Int(m), β, y, incy); return true
        end
        # Apple SME, ahead of the SIMD path. `y` lives in ZA while the columns of A stream past, so
        # the matrix is traversed once rather than once per column: 1013 GB/s against the SIMD
        # path's 118 on an M6. The predicate declines every shape the kernel cannot read directly.
        if _sme_gemv_eligible(eltype(A), Int(m), Int(n), trans, cj, A, x, y, incx, incy, β)
            _sme_gemv!(Int(m), Int(n), Float64(α), A, x, Float64(β), y)
            return true
        end
        if _l2_simd_ok(A, x, y, incx, incy)   # column-panel kernel handles all n; β folded in
            αT = convert(eltype(A), α); βT = convert(eltype(A), β)
            _gemv_n_simd!(Int(m), Int(n), αT, A, x, y, βT, _exactzero(β))
            return true
        end
        if _l2c_ok(A, x, y, incx, incy)       # complex N → OB-structure ri kernel (column-streaming; measured
            αc = convert(eltype(A), α); βc = convert(eltype(A), β)   # ≥ the row-tile at every n on BOTH AVX2 and
            # AVX-512 — the row-tile's 8-col-panel restreaming of y is L3-hostile at mid-n, e.g. Zen4 n=1024
            # 0.77→1.00, n=512 1.11→1.31.
            _exactzero(β) ? _gemv_n_ri_cmplx!(Int(m), Int(n), αc, A, x, y, βc, Val(true)) :
                _gemv_n_ri_cmplx!(Int(m), Int(n), αc, A, x, y, βc, Val(false))
            return true
        end
        if _l2p_ok(A, x, y, incx, incy)       # dual pairs → the SAME ri kernel, tagged (docs/src/dual_l2.md)
            αd = convert(eltype(A), α); βd = convert(eltype(A), β)
            _exactzero(βd) ? _gemv_n_ri_cmplx!(Int(m), Int(n), αd, A, x, y, βd, Val(true)) :
                _gemv_n_ri_cmplx!(Int(m), Int(n), αd, A, x, y, βd, Val(false))
            return true
        end
    else
        # α==0 ⇒ y := βy with A and x NOT referenced (reference ?gemv). The !trans branch above has had
        # this since forever; the trans branch did not, so `gemv 'T'` with α=0 over an A holding Inf/NaN
        # produced NaN in y. Note the output length here is n, not m. Found 2026-08-01 by review.
        if _exactzero(α)
            _scale_y!(Int(n), β, y, incy); return true
        end
        # Apple SME, ahead of the SIMD path — the mirror of the untransposed branch above. The
        # columns of A stream past exactly as they do there; what differs is that each column
        # reduces to one element of `y` instead of scaling into all of them, so the accumulators
        # live in ZA slices and fold at the end of a column group. The SIMD path it displaces runs
        # at DRAM speed while A is still in L2, which is the whole gap: measured 3.7-3.9x from
        # m=512 up, and the predicate declines the small m where the per-group fold does not
        # amortise.
        if _sme_gemvt_eligible(eltype(A), Int(m), Int(n), trans, cj, A, x, y, incx, incy)
            _sme_gemvt!(Int(m), Int(n), Float64(α), A, x, Float64(β), y)
            return true
        end
        if _l2_simd_ok(A, x, y, incx, incy)
            αT = convert(eltype(A), α); βT = convert(eltype(A), β)
            # THE gemv-T THREAD SEAM IS HERE, one level ABOVE `_gemv_t_simd!` — and that is the
            # opposite of gemv-N, deliberately. `_tri_scat!` bypasses `_gemv_n_simd!` by calling the
            # paneldrv directly, so gemv-N could take the pool inside its dispatcher; `_tri_scatT!`
            # does NOT bypass `_gemv_t_simd!` — it calls that very entry (see its definition). The
            # four `_TRSV_*`/`_TRMV_ACC*` entries in `test/perthread_lint_baseline.txt` are justified
            # by trsv and trmv-N never forking a task, so the pool has to go where only the public
            # gemv reaches it. That is this branch: `_gemv!` is the public and C-ABI entry, and the
            # trmv/trsv scatters never call it. (trmv-T threads by its own job kind, over whole
            # output columns; see `_trmv_tcols!`.)
            nw = _gemvt_workers(Int(m), Int(n), eltype(A))
            if nw > 1
                # `blk` decided ONCE here and carried, so the chunks, a lost claim and the serial arm
                # below cannot disagree. Same value this entry has always used.
                GC.@preserve A x y _gemvt_threaded!(
                    Int(m), Int(n), αT, pointer(A), stride(A, 2), _ptr(x), _ptr(y), βT, _exactzero(β), nw,
                    !_gemvt_perscan(Int(m), Int(n), eltype(A))
                )
                return true
            end
            _exactzero(β) ? _gemv_t_simd!(Int(m), Int(n), αT, A, x, βT, y, Val(true)) :
                _gemv_t_simd!(Int(m), Int(n), αT, A, x, βT, y, Val(false))
            return true
        end
        if _l2c_ok(A, x, y, incx, incy)                          # complex T/C → per-column SIMD dot
            αc = convert(eltype(A), α); βc = convert(eltype(A), β)
            cj ? _gemv_tc_cmplx!(Int(m), Int(n), αc, A, x, βc, y, Val(true)) :
                _gemv_tc_cmplx!(Int(m), Int(n), αc, A, x, βc, y, Val(false))
            return true
        end
        if _l2p_ok(A, x, y, incx, incy)                          # dual pairs: 'C' == 'T' (conj is the identity)
            αd = convert(eltype(A), α); βd = convert(eltype(A), β)
            _gemv_tc_cmplx!(Int(m), Int(n), αd, A, x, βd, y, Val(false))
            return true
        end
    end
    return false
end

# gemv on x and y of increment 1, for `_gemv_packed!`. It calls the kernels and not `_gemv!`: `_gemv!` calls
# `_gemv_packed!`, and through a call cycle inference gives up on the inner call, which `juliac --trim`
# rejects.
@noinline function _gemv_unit!(trans::Bool, cj::Bool, m::Int, n::Int, α::Number, A, x, β::Number, y)
    _gemv_kernels!(trans, cj, m, n, α, A, x, 1, β, y, 1) || error("gemv: no kernel for packed operands")
    return
end

function _gemv!(
        trans::Bool, cj::Bool, m::Integer, n::Integer, α::Number, A, x, incx::Integer,
        β::Number, y, incy::Integer
    )
    _gemv_kernels!(trans, cj, m, n, α, A, x, incx, β, y, incy) && return y
    if _gemv_pack_ok(A, x, y, incx, incy)
        return _gemv_packed!(trans, cj, Int(m), Int(n), α, A, x, incx, β, y, incy)
    end
    if !trans
        _scale_y!(Int(m), β, y, incy)
        ix = _start(n, incx)
        @inbounds for j in 1:n
            # No skip for a zero x[j]: the SIMD kernels accumulate every column, and a NaN or Inf in
            # A[:,j] has to reach y the same way on every route.
            axj = α * _ld(x, ix); ix += incx
            iy = _start(m, incy)
            for i in 1:m
                _st!(y, iy, _ld(y, iy) + axj * A[i, j]); iy += incy
            end
        end
    else
        s0 = zero(_et(A)) * zero(_et(x))
        iy = _start(n, incy)
        @inbounds for i in 1:n
            s = s0
            ix = _start(m, incx)
            for jj in 1:m
                aij = cj ? conj(A[jj, i]) : A[jj, i]
                s += aij * _ld(x, ix); ix += incx
            end
            yi = _ld(y, iy)
            _st!(y, iy, (_exactzero(β) ? zero(yi) : β * yi) + α * s); iy += incy
        end
    end
    return y
end

# ── ger DRAM path: NP-column m-inner panel (BLASFEO dger shape), NP = concurrent wide-SIMD A-column RMW
# streams. NP is CALIBRATED per box (bench/calibrate.jl) because the optimal stream count is an intrinsic
# per-core property with NO derivable formula and opposite sign across µarchs — MEASURED (prefetch off, both
# DRAM sizes): Zen5→1, Zen3→4, Zen4→8. Every external cause was eliminated (memory subsystem scales fine on
# both; DIMMs rank-matched; OS/clock cancel in the PB/OB ratio; 4K-aliasing padded out; LLVM znver4≡znver5
# codegen on the same silicon) — so this is a genuine tuning knob, not a µarch hack. Default 4 (a safe middle).
# PDM: Literal — its own comment calls it 'a genuine tuning knob'. TUNABLE, and never made one.
const _GER_PANEL_U = 4                                          # x-vector unroll (ILP)
# Complex ger panel budget — DERIVED from the register file, not swept. A complex column holds 2
# `Vec{2W,T}` coefficient vectors, and `Vec{2W,T}` occupies exactly 2 native registers on every ISA
# (2W·sizeof(T) = 2·_SIMD_BYTES by construction), so a column costs 4 registers; each unrolled x step
# costs another 4 (the vector and its swap-adjacent partner). Reserving ~4 for addresses/temporaries:
#     NP_max = (_NVREG - 4 - 4·U) ÷ 4
# AVX-512 (_NVREG=32, U=2) → 5, so the ladder's 4 fits with room; AVX2 (_NVREG=16, U=1) → 2. Halving U
# on the narrow file is what keeps NP ≥ 2 there at all — with U=2 an AVX2 box could only afford NP=1,
# i.e. no panel. See [[register-ceiling-vs-structure]]: count the vectors actually held live.
const _CGER_U = _NVREG >= 32 ? 2 : 1
# ⚠ SNAPPED DOWN TO A POWER OF TWO, and that is a correctness requirement, not tidiness: the driver's
# `Val` ladder only instantiates NP ∈ {2,4,8}, but advances `jc += np`. A raw budget of 5 selected the
# Val(8) arm while striding 5, which reprocesses columns and reads past the last panel. Caught by the
# correctness check, not by review.
#
# A `Vec{lanes,T}` costs `lanes*sizeof(T) ÷ _SIMD_BYTES` native registers — 2 wide (lanes=2W), 1 narrow
# (lanes=W). Per column: 2 coefficient vectors. Per unroll step: the x vector and its swap partner.
# Reserve ~4 for addresses/temporaries.
# THE Val LADDER, in one place (2026-08-16). `_ger_pdc_cj!` dispatches a COMPILE-TIME `Val` from a
# RUNTIME np and its `else` arm is `Val(8)`, so any np the kernel has no arm for (3/5/6/7) strides by
# np while writing 8 columns — off the end of A. Every np that reaches that kernel must therefore be
# snapped DOWN to {1,2,4,8}. This lived as the same four-way ternary in two places; they must never
# drift, so they now share one definition. `_snap_np(r) <= r` always (snap down, never up), which is
# what keeps a snapped value inside whatever budget the caller computed.
@inline _snap_np(r::Int) = r >= 8 ? 8 : r >= 4 ? 4 : r >= 2 ? 2 : 1
@inline _cger_np_max(half::Bool) = (
    v = half ? 1 : 2;
    _snap_np((_NVREG - 4 - 2 * _CGER_U * v) ÷ (2 * v))
)
const _CGER_NP_MAX_WIDE = _cger_np_max(false)
const _CGER_NP_MAX_HALF = _cger_np_max(true)
# ⚠⚠ FALSIFIED BY THE GATE 2026-08-08 — DO NOT RE-CHASE "MORE STREAMS VIA THE NARROW LAYOUT".
# The idea (from the AOCL disassembly: its zaxpyv uses one `vbroadcastsd` per part, 2 registers per
# column, which is how a competitor affords 8 streams where our wide layout affords 4) was to switch
# the panel to `Vec{W}` coefficients and let NP reach the box's measured `_ger_np()` = 8. It is a
# clean derivation and it MADE THINGS MUCH WORSE. Measured on Zen4, freq-locked, all arms
# same-run, zgeru vs AOCL:
#     n=1024   0.901  ->  0.742     <- severe regression at the L3 boundary
#     n=2048   1.355  ->  1.334
#     n=4096   1.401  ->  1.342
# So the narrow layout does not simply buy streams: halving the vector halves the work per instruction
# and doubles the instruction count on a kernel that is already store-bound, and the extra streams do
# not pay for it. AOCL affording 8 streams is not evidence that 8 streams is what makes AOCL fast here
# — it wins in the A≈L3 band with a ONE-stream axpyv (see `_axpy_cmplx_cold!`), so its register layout
# was never the mechanism. Reading a competitor's shape is a hypothesis generator, not a result.
# The kernel keeps its `Val{HALF}` parameter (it costs nothing and the arm stays measurable), but the
# shipped layout is WIDE and NP stays capped by the wide budget.
@inline _cger_half() = false
# SNAP TO THE Val LADDER, not just to the cap (2026-08-16). `_ger_pdc_cj!` strides the panel loop by the
# RUNTIME `np` but dispatches a COMPILE-TIME `Val`, and its `else` arm assumes `Val(8)` — so any np the
# kernel has no arm for (3/5/6/7) advances by np while writing 8 columns, running off the end of A. The
# power-of-two snap in `_cger_np_max` exists for exactly this reason and says so, but it guards the CAP;
# `min()` passes a smaller odd value straight through it. `_ger_np()`'s measured candidates are all powers
# of two, so this is unreachable by default and only a hand-set `ger_panel_np` Preference selects it —
# which is precisely why it must be clamped HERE, at the single point every caller resolves through,
# rather than trusted to the candidate set. Same ladder as `_cger_np_max` so the two cannot drift.
@inline _cger_np() = _snap_np(min(_ger_np(), _CGER_NP_MAX_WIDE))
# Headroom divisor on the complex-ger DRAM-residency test — see the call site in `_ger_cmplx!`.
#
# 2, i.e. A is treated as DRAM-resident once it occupies HALF of L3. Same criterion and same factor as
# `_trmv_blk!` in this file ("The triangle must fit L2 with HEADROOM (hence 2·A <= L2, not A <= L2): x,
# the output and the streaming share that cache"), for the same physical reason: x, y and the write
# stream compete with A for L3, so an A merely APPROACHING L3 is already non-resident.
#
# GATE-MEASURED on all three boxes, freq-locked, ABBA order-balanced, pb-vs-pb (so the reference arm
# cancels and no cached-arm drift enters). Ratio = den2/den1 on the ONE cell whose classification the
# change flips, against the spread of the cells it does NOT flip — those are controls by construction,
# since the divisor can only alter behaviour inside [L3/2, L3):
#     box                flipped cell        ratio    control band   verdict
#     Zen4    n=1000 (15.3/16M)   0.9713   ±1.2%          -2.9%
#     Zen3    n=1024 (16/32M)     0.9711   ±1.7%          -2.9%
#     Zen5   n=1000 (15.3/16M)   1.0029   ±2.3%          null (24 samples/arm)
# Two µarchs gain 2.9% on DIFFERENT sizes — the rule reproducing, not a per-box fit — and the third is
# unaffected. Zen5 needed 3 replicates/arm before its band was tight enough to adjudicate 3%; at 2
# replicates a control swung 6.4% on its own. Do not read a Zen5 verdict off a 2-replicate run.
#
# ⚠ THE FACTOR IS BRACKETED, NOT FITTED. den=4 (cold at a QUARTER of L3) was measured on Zen4 and
# is WRONG: n=512 (A = 4 MiB of a 16 MiB L3) regressed 8.3% (110623 -> 119791 µs) while every other size
# stayed flat. At a quarter occupancy A really is resident and the per-column warm arm is correct. So
# den=1 is too permissive (misses the 50-100% band, costs 2.9%), den=4 too aggressive, den=2 is the edge.
#
# Measured on zgeru; the criterion is in BYTES (`m*n*csz`) so it carries to cgeru/gerc unchanged.
# PDM: Derived — DRAM residency of A with cache headroom, the `_trmv_blk!` criterion; fleet table above. | tune: candidate
const _CGER_COLD_DEN = @load_preference("cger_cold_den", 2)::Int
# `_force_knob`'s unset sentinel is -1, and a 0 divisor would trap, so anything below 1 means "unset".
@inline _cger_cold_den() = (f = _FKR_cger_cold_den[]; f >= 1 ? f : _CGER_COLD_DEN)
# NP resolution. A Preference (`ger_panel_np`, written by bench/calibrate.jl or the juliac build) PINS it;
# else it is auto-measured ONCE per process on the first DRAM ger via `OncePerProcess` — no __init__, so a
# trimmed .so never runs a benchmark at load. `@static if` (not DCE-by-faith): when the pref IS set (every
# trim/.so build MUST set it), the auto path is NEVER DEFINED → trivially trim-clean.
# ⚠ RUNTIME read, deliberately — NOT `@load_preference`. The MACRO reads at COMPILE time and calls
# `Base.record_compiletime_preference`, which makes the value part of the precompile hash: writing this
# pin would then invalidate the pkgimage and force a full rebuild. That turned "tune once" into
# "precompile, tune, recompile" — ~35 min on an install here. `load_preference` called at runtime
# records nothing (it only registers a dependency when `currently_compiling()`), so a pin written by
# `tune!()` costs a restart, not a rebuild, and re-tuning later is free.
# The value must therefore live in a Ref filled by `__init__`, NOT a const: Preferences' own docstring
# warns that a preference cached in a module global will not be invalidated, which is exactly the
# behaviour we want here but only if nothing else depends on the compile-time value.
# ANY KEY `tune!()` WRITES MUST FOLLOW THIS PATTERN — see `_TUNABLE_KEYS` in tune.jl.
# DUEL DELETED 2026-08-19 — the last OncePerProcess in the tree.
# ger's panel stream count is an INTRINSIC PER-CORE property, not derivable: measured opposite-sign
# across microarchitectures — Zen5 -> 1, Zen3 -> 4, Zen4 -> 8 — on boxes where Zen4 and Zen5 share L2,
# L3, SIMD width AND register count. bench/calibrate.jl's header already documented exactly these three
# values, and a 6-process-per-box scan on 2026-08-19 reproduced them. So this knob is not an open
# derivation problem; it is a per-machine constant, and the project's answer to those is a PIN.
#
# 4 is the default because it is the incumbent this file's own duel fell back to (`isnothing(w) ? 4`
# and the `catch`), i.e. the value already documented as the safe middle of the 1/2/4/8 ladder.
# TO RECOVER YOUR MACHINE'S OPTIMUM: run `bench/calibrate.jl`, which sweeps NP as a RUNTIME kernel
# argument (no recompile per candidate) and writes `ger_panel_np` into LocalPreferences.toml. On the
# fleet that is worth 8 on Zen4 and 1 on Zen5 — this file records the gate measuring np=1 twelve
# percent faster than np=8 at n=2048 there, so the pin is not cosmetic.
# MINIMAX DEFAULT, gate-measured on all three boxes 2026-08-20 (op=ger, arms=pb, forced each arm):
#     np       Zen4   Zen3    Zen5     WORST
#      1         0.884      0.970      1.013 PASS    0.884
#      4         0.935      0.981      0.714 FAIL    0.714   <- was the default
#      8         0.986      0.975      0.800 FAIL    0.800
# THIS KNOB IS GENUINELY PER-MACHINE — the retired duel was RIGHT about it. Its per-box optima are
# 8 / 4 / 1, and Zen4 and Zen5 want 8 vs 1 despite sharing L2, L3, simd AND nvreg. No
# formula reproduces that; a single value is a compromise by construction, not a derivation.
# 1 is chosen by WORST CASE, which is the correct criterion for a value that must run on machines
# nobody has measured: it is the only candidate that collapses nowhere, and the only one that lets
# Zen5 pass at all. The previous default of 4 cost that box 29.5% against its own optimum and
# turned a PASS into a FAIL — the largest regression of the OncePerProcess campaign, and self-inflicted:
# the scan reported 8/4/1 with no pattern, which should have BLOCKED the conversion rather than
# selecting a fallback from it.
# RUN `PureBLAS.tune!()` to replace this with your machine's actual optimum (recovers 8 on Zen4, 4 on
# Zen3). The default only has to be non-catastrophic until then.
# PDM: Measured — optimum 8/4/1 on boxes that agree on L2/L3/width; tracks DRAM write streams. | tune: 22 s
const _GER_NP = something(@load_preference("ger_panel_np", nothing), 1)::Int   # req8-ok: minimax, table above
@inline _ger_np() = (f = _FKR_ger_panel_np[]; f >= 0 ? f : _GER_NP)

@generated function _ger_panel!(
        Aptr::Ptr{T}, lda::Int, xp::Ptr{T}, yp::Ptr{T},
        jc::Int, m::Int, α::T, pf::Int, ::Val{NP}, ::Val{U}
    ) where {T, NP, U}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); step = U * W
    body = quote
        lanes = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...)))
    end
    for c in 1:NP
        push!(body.args, :($(Symbol(:ay, c)) = $V(α * unsafe_load(yp, jc + $c))))       # α·y[jc+c-1]
        push!(body.args, :($(Symbol(:ac, c)) = Aptr + (jc + $(c - 1)) * lda * $sz))      # column base
    end
    main = quote end
    for u in 1:U
        push!(main.args, :($(Symbol(:xv, u)) = vload($V, xp + (i + $((u - 1) * W)) * $sz)))
    end
    for c in 1:NP
        push!(
            main.args, quote
                if pf > 0                                                                    # dense prefetch of this A-column pf ahead
                    pb = $(Symbol(:ac, c)) + (i + pf) * $sz
                    for cl in 0:$_CACHELINE:$(step * sz - 1)
                        _prefetch(pb + cl)
                    end
                end
            end
        )
        for u in 1:U
            push!(main.args, :(p = $(Symbol(:ac, c)) + (i + $((u - 1) * W)) * $sz))
            push!(main.args, :(vstore(muladd($(Symbol(:ay, c)), $(Symbol(:xv, u)), vload($V, p)), p)))
        end
    end
    push!(body.args, :(i = 0))
    push!(
        body.args, :(
            while i + $step <= m
                $main; i += $step
            end
        )
    )
    tail = quote
        msk = lanes < (m - i); xt = vload($V, xp + i * $sz, msk)
    end
    for c in 1:NP
        push!(tail.args, :(pt = $(Symbol(:ac, c)) + i * $sz))
        push!(tail.args, :(vstore(muladd($(Symbol(:ay, c)), xt, vload($V, pt, msk)), pt, msk)))
    end
    push!(
        body.args, :(
            while i < m
                $tail; i += $W
            end
        )
    )
    push!(body.args, :(return nothing))
    return body
end

@inline function _ger_panel_driver!(m::Int, n::Int, α::T, x, y, A, ::Val{NP}) where {T <: BlasReal, NP}
    GC.@preserve A x y begin
        # `_ptr` not `pointer`: the C-ABI entry passes raw `Ptr` vectors (a pointer IS the densest
        # unit-stride representation) and `pointer(::Ptr)` is undefined. `_ptr(::Ptr) = p` /
        # `_ptr(a) = pointer(a)` const-folds either way, so the native path is unchanged.
        Aptr = pointer(A); xptr = _ptr(x); yptr = _ptr(y); lda = stride(A, 2); sz = sizeof(T)
        jc = 0
        @inbounds while jc < n
            if jc + NP <= n && !_ger_zero_coef(α, yptr, jc, NP, false)
                _ger_panel!(Aptr, lda, xptr, yptr, jc, m, α, 0, Val(NP), Val(_GER_PANEL_U))   # pf=0: NP is the lever
                jc += NP
            else
                # Column by column, skipping a zero coefficient: the remainder columns (< NP), and a
                # full group that holds a zero coefficient (see `_ger_zero_coef`).
                je = min(n, jc + NP)
                while jc < je
                    ayj = α * unsafe_load(yptr, jc + 1)
                    _exactzero(ayj) || _axpy_simd!(m, ayj, xptr, Aptr + jc * lda * sz, 0)
                    jc += 1
                end
            end
        end
    end
    return A
end

# Does any of the `np` columns after `jc` have the coefficient α·y[j] (α·conj(y[j]) for `cj`) exactly
# zero? ger leaves such a column untouched, as reference `?ger` does (`IF (Y(JY).NE.ZERO)`): adding
# 0·x would write NaN where x is Inf or NaN and turn a -0.0 into +0.0. A panel kernel updates all of
# its columns, so a group with a zero coefficient goes column by column instead. One multiply and
# compare per column, outside the row loop.
@inline function _ger_zero_coef(α, yp::Ptr, jc::Int, np::Int, cj::Bool)
    z = false
    for c in 1:np
        yj = unsafe_load(yp, jc + c)
        z |= _exactzero(α * (cj ? conj(yj) : yj))
    end
    return z
end

# Static Val ladder: runtime NP (from _ger_np()) → a compile-time Val{NP} driver call. One branch, each arm
# statically dispatched (no dynamic Val(NP) in the hot loop → zero-alloc, StrictMode-clean).
@inline function _ger_paneldrv_np(m::Int, n::Int, α::T, x, y, A, np::Int) where {T <: BlasReal}
    return np == 1 ? _ger_panel_driver!(m, n, α, x, y, A, Val(1)) :
        np == 2 ? _ger_panel_driver!(m, n, α, x, y, A, Val(2)) :
        np == 4 ? _ger_panel_driver!(m, n, α, x, y, A, Val(4)) :
        _ger_panel_driver!(m, n, α, x, y, A, Val(8))
end

# THE THREADING ENTRY. It sits here rather than in `_ger!` so that `_sme_ger_eligible` keeps its
# position AHEAD of the pool without a second guard: `_ger!` asks SME first and only falls through to
# this. That ordering is required, not incidental — the matrix unit is shared by the cluster, so an
# SME-eligible call that took the pool would trade one fast engine for several slow ones.
@inline function _ger_simd!(m::Int, n::Int, α::T, x, y, A) where {T <: BlasReal}
    nw = _ger_workers(m, n, T)
    if nw > 1
        GC.@preserve A x y _ger_threaded!(m, n, α, _ptr(x), _ptr(y), pointer(A), stride(A, 2), nw)
        return A
    end
    return _ger_simd!(m, n, α, x, y, A, n)
end

# `nroute` IS THE UNDIVIDED COLUMN COUNT, and for `ger` it is a PERFORMANCE token rather than a req#11
# one — which is worth stating, because every other route token in this library is a correctness
# device. The two arms below are bit-for-bit identical: each folds α into `y[j]` first (`ayj` here,
# `ay$c` in `_ger_panel!`) and each `A[i,j]` is written exactly once, so there is no accumulation
# order for a partition to change. What a column-split worker WOULD get wrong is the arm: holding
# 1/nw of the columns it sees 1/nw of the bytes and takes the cache-resident per-column path where
# the whole problem wants the DRAM panel. Threaded callers pass the whole `n`; everyone else passes
# their own, which is the undivided case.
@inline function _ger_simd!(m::Int, n::Int, α::T, x, y, A, nroute::Int) where {T <: BlasReal}
    # DRAM-bound (A > L3) → m-inner panel with a per-box stream count (`_ger_np()`: Preference or auto-measured). The optimal number
    # of concurrent wide-SIMD write-streams is an intrinsic per-core property with NO derivable formula and
    # OPPOSITE sign across µarchs (measured, prefetch off: Zen5→NP1, Zen3→NP4, Zen4→NP8; all external causes —
    # memory, DIMMs, OS, codegen, aliasing — eliminated). So it's calibrated per box (see bench/calibrate.jl),
    # not gated by a µarch `if`. Cache-resident A stays on the simple per-column axpy below (gates small-n).
    m * nroute * sizeof(T) >= _L3_BYTES && return _ger_paneldrv_np(m, n, α, x, y, A, _ger_np())  # ≥: A that fills L3 leaves no room for x/y ⇒ panel (Zen3 n=2048: A=L3 exactly, per-column 0.97 → panel 1.04)
    pf = 0                                               # cache-resident: prefetch never helped (regressed n=512)
    GC.@preserve A x y begin
        # `_ptr` not `pointer`: the C-ABI entry passes raw `Ptr` vectors (a pointer IS the densest
        # unit-stride representation) and `pointer(::Ptr)` is undefined. `_ptr(::Ptr) = p` /
        # `_ptr(a) = pointer(a)` const-folds either way, so the native path is unchanged.
        Aptr = pointer(A); xptr = _ptr(x); yptr = _ptr(y); lda = stride(A, 2); sz = sizeof(T)
        @inbounds for j in 1:n
            ayj = α * unsafe_load(yptr, j)
            _exactzero(ayj) || _axpy_simd!(m, ayj, xptr, Aptr + (j - 1) * lda * sz, pf)  # A[:,j] += ayj·x
        end
    end
    return A
end

# Complex rank-1 PANEL: NP columns per pass, x loaded once and reused across all of them — the complex
# mirror of `_ger_panel!`. Structure and register accounting are the only differences worth stating:
# a complex coefficient needs TWO live vectors per column (the α·y[j] broadcast and its sign-alternated
# partner for the swap-adjacent product) against the real kernel's one, and each is `Vec{2W}` = two
# native registers, so a column costs 4 registers here versus 1 there. That is why NP is capped by
# `_NVREG` at the call site rather than inheriting the real path's value unexamined.
# THE SAME BODY SERVES THE DUAL ger (docs/src/dual_l2.md §2.3): the inner update is the axpy form
# `A += ay·x` with the hoisted pair scalar `ay = α·y[j]`, so the tag is exactly the axpy tag — the cross
# term `_pair_oddsel` (swap-adjacent / `[0, x_v, …]`) and the sign vector (`[−ai,+ai,…]` / `[−0,+ai,…]`).
# The dual value lane therefore adds `0·(−0) = −0`, which changes no bit of it: an infinite `x_v` stays
# infinite, as in the scalar tail. Of the four scalar
# products in α·x_i·y_j only `x_p·y_p` is ε², and it never forms: `x_p` only ever meets `ay_v`. The scalar tail
# is per-algebra. The complex instantiation is byte-identical (bench/probes/dual_l23_native.jl).
@inline _ger_panel_cmplx!(Ap::Ptr{Complex{T}}, lda::Int, xp::Ptr{Complex{T}}, yp::Ptr{Complex{T}}, jc::Int, m::Int, α::Complex{T}, np::Val, cj::Val, u::Val, half::Val) where {T <: BlasReal} =
    _ger_pair_panel!(Val(:cplx), Ap, lda, xp, yp, jc, m, α, np, cj, u, half)
@generated function _ger_pair_panel!(
        ::Val{ALG}, Ap::Ptr{P}, lda::Int, xp::Ptr{P}, yp::Ptr{P},
        jc::Int, m::Int, α::P, ::Val{NP}, ::Val{CJ}, ::Val{U}, ::Val{HALF}
    ) where {ALG, P, NP, CJ, U, HALF}
    T = fieldtype(P, 1); cplx = ALG === :cplx
    # HALF picks the accumulator/coefficient width. `Vec{2W}` is 2 native registers, `Vec{W}` is 1, so
    # a column costs 4 registers wide and 2 narrow — and that is precisely what caps NP. AOCL's zaxpyv
    # uses the narrow layout (one `vbroadcastsd` per part), which is how it affords 8 streams where our
    # wide layout could only afford 4. Same trick `_CGEMVT_HALF` already plays for gemv-T/C.
    W = _vwidth(T); lanes = HALF ? W : 2W; cstep = lanes ÷ 2   # complex elements per vector
    V2 = Vec{lanes, T}; sz = sizeof(T); step = U * cstep
    body = quote
        pxr = Ptr{$T}(xp)                                # real-interleaved views for the vector loads
        par = Ptr{$T}(Ap)
    end
    for c in 1:NP
        # ay = α·(cj ? conj(y[j]) : y[j]) — the SAME scalar the per-column path forms, so the two paths
        # are bit-identical per element and the panel is a pure scheduling change.
        ay = Symbol(:ay, c)
        re = cplx ? :(real($ay)) : :(_parts($ay)[1]); im = cplx ? :(imag($ay)) : :(_parts($ay)[2])
        push!(body.args, :($(Symbol(:yv, c)) = unsafe_load(yp, jc + $c)))
        push!(body.args, :($ay = α * $(CJ ? :(conj($(Symbol(:yv, c)))) : Symbol(:yv, c))))
        push!(body.args, :($(Symbol(:ar, c)) = $V2($re)))
        push!(
            body.args, :(
                $(Symbol(:si, c)) = $V2(
                    $(
                        Expr(
                            :tuple, (
                                iseven(l) ? (cplx ? :(-$im) : -zero(T)) :
                                    im for l in 0:(lanes - 1)
                            )...
                        )
                    )
                )
            )
        )
        push!(body.args, :($(Symbol(:ac, c)) = par + (jc + $(c - 1)) * lda * 2 * $sz))
    end
    main = quote end
    for u in 1:U
        push!(main.args, :($(Symbol(:xv, u)) = vload($V2, pxr + (i + $((u - 1) * cstep)) * 2 * $sz)))
        push!(main.args, :($(Symbol(:xs, u)) = $(_pair_oddsel(ALG, V2, lanes, Symbol(:xv, u)))))
    end
    for c in 1:NP, u in 1:U
        push!(main.args, :(p = $(Symbol(:ac, c)) + (i + $((u - 1) * cstep)) * 2 * $sz))
        push!(main.args, :(t = muladd($(Symbol(:xv, u)), $(Symbol(:ar, c)), vload($V2, p))))
        push!(main.args, :(vstore(muladd($(Symbol(:xs, u)), $(Symbol(:si, c)), t), p)))
    end
    tail = quote end
    for c in 1:NP
        push!(
            tail.args, quote
                j = i + 1
                xr = unsafe_load(pxr, 2j - 1); xi = unsafe_load(pxr, 2j)
                q = $(Symbol(:ac, c)); ar = $(cplx ? :(real($(Symbol(:ay, c)))) : :(_parts($(Symbol(:ay, c)))[1]))
                ai = $(cplx ? :(imag($(Symbol(:ay, c)))) : :(_parts($(Symbol(:ay, c)))[2]))
                $(
                    cplx ? :(unsafe_store!(q, unsafe_load(q, 2j - 1) + ar * xr - ai * xi, 2j - 1)) :   # same association as before
                        :(unsafe_store!(q, unsafe_load(q, 2j - 1) + ar * xr, 2j - 1))
                )
                unsafe_store!(q, unsafe_load(q, 2j) + ar * xi + ai * xr, 2j)
            end
        )
    end
    push!(body.args, :(i = 0))
    push!(
        body.args, :(
            while i + $step <= m
                $main; i += $step
            end
        )
    )
    push!(
        body.args, :(
            while i < m
                $tail; i += 1
            end
        )
    )
    push!(body.args, :(return nothing))
    return body
end

# Static Val ladder: runtime NP → compile-time Val{NP}, one branch, each arm statically dispatched (no
# dynamic Val in the hot path → allocation-free, StrictMode-clean). Mirrors `_ger_paneldrv_np`.
# The ger drivers are generic over the pair type `P` (Complex{T} or Dual{Tag,T,1}); complex unchanged.
@inline function _ger_paneldrv_cmplx!(
        m::Int, n::Int, α::P, x, y, A, cj::Bool, np::Int
    ) where {P}
    h = _cger_half()
    return cj ?
        (
            h ? _ger_pdc_cj!(m, n, α, x, y, A, np, Val(true), Val(true)) :
            _ger_pdc_cj!(m, n, α, x, y, A, np, Val(true), Val(false))
        ) :
        (
            h ? _ger_pdc_cj!(m, n, α, x, y, A, np, Val(false), Val(true)) :
            _ger_pdc_cj!(m, n, α, x, y, A, np, Val(false), Val(false))
        )
end
@inline function _ger_pdc_cj!(
        m::Int, n::Int, α::P, x, y, A, np::Int, ::Val{CJ}, ::Val{HALF}
    ) where {P, CJ, HALF}
    GC.@preserve A x y begin
        Ap = pointer(A); xp = _ptr(x); yp = _ptr(y); lda = stride(A, 2); csz = sizeof(P)
        jc = 0
        @inbounds while jc < n
            if jc + np <= n && !_ger_zero_coef(α, yp, jc, np, CJ)
                if np == 2
                    _ger_pair_panel!(_palg(P), Ap, lda, xp, yp, jc, m, α, Val(2), Val(CJ), Val(_CGER_U), Val(HALF))  # req8-ok: candidate arm
                elseif np == 4
                    _ger_pair_panel!(_palg(P), Ap, lda, xp, yp, jc, m, α, Val(4), Val(CJ), Val(_CGER_U), Val(HALF))  # req8-ok: candidate arm
                else
                    _ger_pair_panel!(_palg(P), Ap, lda, xp, yp, jc, m, α, Val(8), Val(CJ), Val(_CGER_U), Val(HALF))  # req8-ok: candidate arm
                end
                jc += np
            else
                # Column by column, skipping a zero coefficient: the remainder columns (< np), and a
                # full group that holds a zero coefficient (see `_ger_zero_coef`).
                je = min(n, jc + np)
                while jc < je
                    yj = CJ ? conj(unsafe_load(yp, jc + 1)) : unsafe_load(yp, jc + 1)
                    ayj = α * yj
                    # `_cold!`, not `_simd!`: the driver only runs when A does not fit L3, so these columns are
                    # just as non-resident as a panel one. Sizing residency from the column's own
                    # bytes here would pick the cache-resident arm for a cold stream.
                    _exactzero(ayj) ||
                        _axpy_pair_cold!(_palg(P), m, _parts(ayj)..., xp, Ap + jc * lda * csz)
                    jc += 1
                end
            end
        end
    end
    return A
end

# Complex rank-1: A[:,j] += (α·(cj ? conj(y[j]) : y[j]))·x, routed by the footprint of A.
#
# * A below `_L3_BYTES ÷ _cger_cold_den()`: one column per pass, the arm chosen by the column length.
# * A from there on: every column misses the private caches however short it is, so one column per pass
#   with the cold arm (`_axpy_pair_cold!`), which keeps the most lines of A in flight.
# * A of at least L3: under cyclic reuse no line of A is left in L3, and several columns per pass keep
#   more memory banks busy than one. The number of columns is `_cger_np()`, the measured stream count
#   capped by the register budget of a complex column; 1 keeps the cold arm. Zen4 with a 16 MiB L3, 4
#   columns against 1: 0.90 at A = 15.3 MiB, 1.04 at 16, 1.24 at 22, 1.35 at 64.
#
# The routes differ in speed only. The footprint is that of the call, not of a column.
function _ger_cmplx!(m::Int, n::Int, α::P, x, y, A, cj::Bool) where {P}
    bytes = m * n * sizeof(P)
    # Val, not Bool: the arm is fixed for the whole sweep, so it must not be a branch in the column loop.
    bytes >= _L3_BYTES ÷ _cger_cold_den() || return _ger_cmplx_percol!(m, n, α, x, y, A, cj, Val(false))
    np = bytes >= _L3_BYTES ? _cger_np() : 1
    return np >= 2 ? _ger_paneldrv_cmplx!(m, n, α, x, y, A, cj, np) :
        _ger_cmplx_percol!(m, n, α, x, y, A, cj, Val(true))
end

# One column per pass. `COLD`: the caller sweeps a matrix that is not cache-resident, so every column
# takes the cold arm, whatever its own length says.
@inline function _ger_cmplx_percol!(
        m::Int, n::Int, α::P, x, y, A, cj::Bool, ::Val{COLD}
    ) where {P, COLD}
    csz = sizeof(P)
    GC.@preserve A x y begin
        Aptr = pointer(A); xptr = _ptr(x); yptr = _ptr(y); lda = stride(A, 2)
        @inbounds for j in 1:n
            yj = cj ? conj(unsafe_load(yptr, j)) : unsafe_load(yptr, j)
            ayj = α * yj
            _exactzero(ayj) && continue
            p = Aptr + (j - 1) * lda * csz
            ar, ai = _parts(ayj)
            COLD ? _axpy_pair_cold!(_palg(P), m, ar, ai, xptr, p) :
                _axpy_pair_simd!(_palg(P), m, ar, ai, xptr, p)
        end
    end
    return A
end

# A := α·x·yᵀ + A  (geru); cj=true gives α·x·yᴴ (gerc).
function _ger!(cj::Bool, m::Integer, n::Integer, α::Number, x, incx::Integer, y, incy::Integer, A)
    _exactzero(α) && return A
    if _l2_simd_ok(A, x, y, incx, incy)
        # The SME kernel updates every column, so it is declined when some coefficient α·y[j] is zero
        # and that column has to stay untouched (`_ger_zero_coef`); one pass over y, made only where
        # the SME route exists.
        if _sme_ger_eligible(eltype(A), Int(m), Int(n), cj, A, x, y, incx, incy) &&
                !(GC.@preserve y _ger_zero_coef(Float64(α), _ptr(y), 0, Int(n), false))
            return _sme_ger!(Int(m), Int(n), Float64(α), x, y, A)
        end
        return _ger_simd!(Int(m), Int(n), convert(eltype(A), α), x, y, A)
    end
    if _l2c_ok(A, x, y, incx, incy)
        return _ger_cmplx!(Int(m), Int(n), convert(eltype(A), α), x, y, A, cj)
    end
    if _l2p_ok(A, x, y, incx, incy)                          # dual pairs: gerc == geru (conj is the identity)
        return _ger_cmplx!(Int(m), Int(n), convert(eltype(A), α), x, y, A, false)
    end
    iy = _start(n, incy)
    @inbounds for j in 1:n
        yj = cj ? conj(_ld(y, iy)) : _ld(y, iy); iy += incy
        ayj = α * yj
        if !_exactzero(ayj)
            ix = _start(m, incx)
            for i in 1:m
                A[i, j] += ayj * _ld(x, ix); ix += incx
            end
        end
    end
    return A
end

# ── symv / hemv (symmetric / Hermitian matrix-vector) ──────────────────────────────────────────
# symv: y := α·A·x + β·y, A symmetric, only the `up` triangle stored. Each stored A[i,j] feeds BOTH
# y[i] (via x[j]) and y[j] (via x[i], since A[j,i]=A[i,j]) — so one pass over the triangle does an
# axpy AND a dot per column, reading the column ONCE (symv is memory-bound: 2× A traffic would fail
# the gate). Fused single-read column kernel below; scalar remainder (< W per column, cheap).

# Two-lane vectors: the dot of `_symv_col!` runs in two accumulators. With one, the column runs at
# the latency of a single multiply-add chain. Apple, ns per column at length 16 | 32 | 64 | 128, one
# accumulator 4.12 | 7.93 | 15.3 | 29.6, two 3.93 | 5.17 | 8.42 | 16.3, four 3.82 | 4.74 | 8.13 |
# 15.4; spmv at order 64 | 100 | 128 (all columns through this kernel) 389 | 938 | 1521 ns with
# one, 304 | 677 | 1089 with two.
const _SYMV_COL_TWO = _vwidth(Float64) == 2   # req8-ok: measured at two lanes only, table above

# Over a column segment of length L: y[k] += axj·a[k]  AND  return Σ a[k]·x[k].  (a = A-segment.)
@inline function _symv_col!(L::Int, axj::T, aptr::Ptr{T}, xptr::Ptr{T}, yptr::Ptr{T}) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    acc = zero(V); axv = V(axj); i = 0; nf = L - rem(L, W)
    if _SYMV_COL_TWO && W == 2
        acc2 = zero(V); n2 = L - rem(L, 2W)
        while i < n2
            av = vload(V, aptr + i * sz); av2 = vload(V, aptr + (i + W) * sz)
            vstore(muladd(axv, av, vload(V, yptr + i * sz)), yptr + i * sz)
            vstore(muladd(axv, av2, vload(V, yptr + (i + W) * sz)), yptr + (i + W) * sz)
            acc = muladd(av, vload(V, xptr + i * sz), acc)
            acc2 = muladd(av2, vload(V, xptr + (i + W) * sz), acc2)
            i += 2W
        end
        acc += acc2
    end
    while i < nf
        av = vload(V, aptr + i * sz)
        vstore(muladd(axv, av, vload(V, yptr + i * sz)), yptr + i * sz)   # y += axj·a
        acc = muladd(av, vload(V, xptr + i * sz), acc)                    # acc += a·x
        i += W
    end
    s = sum(acc)
    @inbounds while i < L            # scalar remainder (< W)
        a = unsafe_load(aptr, i + 1)
        unsafe_store!(yptr, muladd(axj, a, unsafe_load(yptr, i + 1)), i + 1)
        s += a * unsafe_load(xptr, i + 1)
        i += 1
    end
    return s
end

# PDM: Literal — a cap; the consumer's `min(_SYMV_NB, _vwidth(T))` gives 8 on AVX-512 and 4 on AVX2.
const _SYMV_NB = 8   # symv column-panel width (= # of gemv-T dot accumulators in the microkernel)
# Columns per dense symv panel: one dot accumulator per column, and as many of them as keep
# `_ILP_TARGET` lanes in flight, so 8 columns at two lanes, 4 at four and 8 at eight. A panel wider
# than one vector takes its diagonal block in `cld(NB, W)` vectors. Apple, two lanes, ns per call
# of the upper product with 2 | 4 | 8 columns per panel: order 64 315 | 248 | 228, 128 1099 |
# 767 | 660, 256 4532 | 3258 | 2859, 1024 91306 | 52064 | 44024; gate cells, 2 against 8 columns:
# order 50 1.38, 64 1.47, 100 1.43, 128 1.60, 256 1.56, 512 1.14, 1000 1.14, 2048 1.03.
@inline _symv_nb(::Type{T}) where {T} = min(_SYMV_NB, max(_vwidth(T), _ILP_TARGET ÷ _vwidth(T)))
# symv row-panel height in vectors — its OWN const, NOT _GEMV_MR: symv's off-block fuses NB axpy +
# NB dot accumulators per column, so it is far more register-hungry than plain gemv-N. 4 fits AVX2's
# 16 ymm; the gemv-N MR=8 bump spilled symv (Zen3 1.13→0.86). AVX-512 kept 4 before, keeps 4 here.
# PDM: Literal — FLEET-VALIDATED 2026-08-21, best-or-tied on all 3 µarchs. MR=8 LOSES on both AVX-512 boxes (Zen4 -3.6% @1024, Zen5 -6.3/-3.0/-9.7%), so the register-file derivation is FALSIFIED, not unwritten. MR=6 loses 8-13% on AVX2. MR=2 is inconsistent (wins some sizes, loses others, on both boxes).
#
# ↑ SUPERSEDED 2026-09-11: "MR=2 is inconsistent" was measured L3-RESIDENT. symv's red cells
# (2048 / 2100 / 4096) have working sets of 16.1 / 17.0 / 64.1 MiB against a 16 MiB L3 — a different
# regime, in which MR=2 is the better value on essentially every point of the fleet. MR=2 / MR=4,
# gate-exact, ONE SIZE PER PROCESS, every MR verified against a dense symmetric reference:
#     box            n=1024    n=2048    n=4096
#     Zen4     1.0044    1.0453    1.0361
#     Zen3          1.0063    1.0159    1.0015
#     Zen5    0.9892    1.0208    1.0002
# Eight of nine points win or tie; the one loss is Zen5 n=1024 at -1.1%, where symv has no
# red cell. Bounded regret: worst -1.1%, best +4.5%, and the gains sit exactly on the out-of-L3
# sizes that are red. That is a validated literal, not a per-µarch fit — the same value is best on
# all three µarchs.
#
# ⚠ The MECHANISM is NOT established, and the obvious one is falsified: I predicted a LARGER MR
# would help by visiting each of the NB=8 column streams deeper before jumping lda (DRAM row
# locality). The sign is the opposite. Do not re-derive from that story. `_symv_simd!` keeps its
# `Val{MR}` parameter so the next attempt starts from a measurement.
#
# MR=6 and above lose badly out of L3 on every box (0.87-0.96), so this is not "smaller is always
# better" either — 2 and 4 are close and everything above them falls away.
#
# Also measured, for whoever picks symv up next: it is NOT bandwidth-bound. Against a same-bytes
# `asum` read stream on Zen4, symv reaches 0.700 / 0.627 / 0.652 at n=1024 / 2048 / 4096. Part
# of that is structural (8 strided column streams plus x and a y RMW, versus one contiguous stream),
# but the gate only asks for AOCL's ~5%.
const _SYMV_MR = 2

# Codegen helper (runs at @generated expansion): emit a K-vector off-diagonal row-block at row `i`,
# accumulating gemv-N into y (yp) and gemv-T into the d_c (one A load feeds both). masked ⇒ guard
# each vector by k_v < rmn. Shared by the lower/upper panel kernels.
function _symv_offblk_expr(W, V, sz, NB, K, masked)
    q = Expr(:block)
    masked && for v in 1:K
        push!(q.args, :($(Symbol(:k, v)) = (lanes + $((v - 1) * W)) < rmn))
    end
    ld = (p, v) -> masked ? :(vload($V, $p + (i + $((v - 1) * W)) * $sz, $(Symbol(:k, v)))) :
        :(vload($V, $p + (i + $((v - 1) * W)) * $sz))
    for v in 1:K
        push!(q.args, :($(Symbol(:yy, v)) = $(ld(:yp, v))))
    end
    for v in 1:K
        push!(q.args, :($(Symbol(:xx, v)) = $(ld(:xp, v))))
    end
    for c in 1:NB
        for v in 1:K
            ap = masked ? :(vload($V, Ap + (i + $((v - 1) * W) + $(c - 1) * lda) * $sz, $(Symbol(:k, v)))) :
                :(vload($V, Ap + (i + $((v - 1) * W) + $(c - 1) * lda) * $sz))
            push!(q.args, :($(Symbol(:aa, v)) = $ap))
        end
        for v in 1:K
            push!(q.args, :($(Symbol(:yy, v)) = muladd($(Symbol(:aa, v)), $(Symbol(:xj, c)), $(Symbol(:yy, v)))))
            push!(q.args, :($(Symbol(:d, c)) = muladd($(Symbol(:aa, v)), $(Symbol(:xx, v)), $(Symbol(:d, c)))))
        end
    end
    for v in 1:K
        push!(
            q.args, masked ? :(vstore($(Symbol(:yy, v)), yp + (i + $((v - 1) * W)) * $sz, $(Symbol(:k, v)))) :
                :(vstore($(Symbol(:yy, v)), yp + (i + $((v - 1) * W)) * $sz))
        )
    end
    return q
end

# Unified LOWER panel: cols 0:NB-1, rows 0:M-1 (stored r≥c). The triangular diagonal block (rows
# 0:NB-1, one masked vector) feeds the SAME d_c vector accumulators as the off-diagonal rectangle
# (rows NB:M-1) → ONE reduction per column and a vectorized diagonal (the small-n win). The diagonal
# entry is taken once via the axpy (mask r≥c); the dot (mask r>c) is strictly-lower. α in xj_c.
# The NB x NB diagonal block of a symv panel wider than one vector, rows `r0` to `r0 + NB - 1` of the
# panel: vector v holds rows (v-1)W to vW-1 of the block. Column c adds to y the rows on its stored
# side of the diagonal (the diagonal included) and takes the rows strictly on that side into its dot.
# The other rows of a vector are loaded (they lie inside A) and masked out.
function _symv_diag_vectors!(body, W, V, sz, NB, up::Bool, r0)
    K = cld(NB, W)
    for v in 1:K
        o = (v - 1) * W
        push!(body.args, :($(Symbol(:mb, v)) = (lanes + $o) < $NB))
        push!(body.args, :($(Symbol(:yb, v)) = vload($V, yp + ($r0 + $o) * $sz, $(Symbol(:mb, v)))))
        push!(body.args, :($(Symbol(:xb, v)) = vload($V, xp + ($r0 + $o) * $sz, $(Symbol(:mb, v)))))
    end
    for c in 1:NB, v in (up ? (1:cld(c, W)) : ((fld(c - 1, W) + 1):K))
        o = (v - 1) * W; yb = Symbol(:yb, v); d = Symbol(:d, c)
        push!(body.args, :(acd = vload($V, Ap + ($r0 + $o + $(c - 1) * lda) * $sz, $(Symbol(:mb, v)))))
        ymask = up ? :((lanes + $o) <= $(c - 1)) : :((lanes + $o) >= $(c - 1))
        dmask = up ? :((lanes + $o) < $(c - 1)) : :((lanes + $o) > $(c - 1))
        push!(body.args, :($yb = vifelse($ymask, muladd($(Symbol(:xj, c)), acd, $yb), $yb)))
        push!(body.args, :($d = vifelse($dmask, muladd(acd, $(Symbol(:xb, v)), $d), $d)))
    end
    for v in 1:K
        push!(body.args, :(vstore($(Symbol(:yb, v)), yp + ($r0 + $((v - 1) * W)) * $sz, $(Symbol(:mb, v)))))
    end
    return body
end

@generated function _symv_lowerpanel!(
        M::Int, α::T, Ap::Ptr{T}, lda::Int, xp::Ptr{T}, yp::Ptr{T},
        ::Val{MR}, ::Val{NB}
    ) where {T, MR, NB}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); mr = MR * W
    body = quote end
    push!(body.args, :(lanes = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...)))))
    for c in 1:NB
        push!(body.args, :($(Symbol(:xj, c)) = $V(α * unsafe_load(xp, $c))))
        push!(body.args, :($(Symbol(:d, c)) = zero($V)))
    end
    if NB <= W
        push!(body.args, :(mblk = lanes < $NB))
        push!(body.args, :(yblk = vload($V, yp, mblk)))
        push!(body.args, :(xblk = vload($V, xp, mblk)))
        for c in 1:NB
            push!(body.args, :(acd = vload($V, Ap + $(c - 1) * lda * $sz, mblk)))
            push!(body.args, :(yblk = vifelse(lanes >= $(c - 1), muladd($(Symbol(:xj, c)), acd, yblk), yblk)))
            push!(body.args, :($(Symbol(:d, c)) = vifelse(lanes > $(c - 1), muladd(acd, xblk, $(Symbol(:d, c))), $(Symbol(:d, c)))))
        end
        push!(body.args, :(vstore(yblk, yp, mblk)))
    else
        _symv_diag_vectors!(body, W, V, sz, NB, false, :(0))
    end
    push!(
        body.args, :(
            i = $NB; nfull = M - rem(M - $NB, $mr); while i < nfull
                $(_symv_offblk_expr(W, V, sz, NB, MR, false)); i += $mr
            end
        )
    )
    branches = _symv_offblk_expr(W, V, sz, NB, 1, true)
    for k in 2:MR
        branches = Expr(:if, :(rmn > $((k - 1) * W)), _symv_offblk_expr(W, V, sz, NB, k, true), branches)
    end
    push!(
        body.args, :(
            if i < M
                rmn = M - i; $branches
            end
        )
    )
    for c in 1:NB
        push!(body.args, :(unsafe_store!(yp, muladd(α, sum($(Symbol(:d, c))), unsafe_load(yp, $c)), $c)))
    end
    push!(body.args, :(return nothing))
    return body
end

# Unified UPPER panel: cols 0:NB-1 (global jb+c), rows 0:M-1 with M=jb+NB (stored r≤jb+c). Off-diagonal
# rectangle rows 0:dboff-1 (dboff=M-NB=jb) THEN triangular diagonal block rows dboff:dboff+NB-1.
@generated function _symv_upperpanel!(
        M::Int, α::T, Ap::Ptr{T}, lda::Int, xp::Ptr{T}, yp::Ptr{T},
        ::Val{MR}, ::Val{NB}
    ) where {T, MR, NB}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); mr = MR * W
    body = quote end
    push!(body.args, :(lanes = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...)))))
    push!(body.args, :(dboff = M - $NB))
    for c in 1:NB
        push!(body.args, :($(Symbol(:xj, c)) = $V(α * unsafe_load(xp, dboff + $c))))
        push!(body.args, :($(Symbol(:d, c)) = zero($V)))
    end
    push!(
        body.args, :(
            i = 0; nfull = dboff - rem(dboff, $mr); while i < nfull
                $(_symv_offblk_expr(W, V, sz, NB, MR, false)); i += $mr
            end
        )
    )
    branches = _symv_offblk_expr(W, V, sz, NB, 1, true)
    for k in 2:MR
        branches = Expr(:if, :(rmn > $((k - 1) * W)), _symv_offblk_expr(W, V, sz, NB, k, true), branches)
    end
    push!(
        body.args, :(
            if i < dboff
                rmn = dboff - i; $branches
            end
        )
    )
    if NB <= W
        push!(body.args, :(mblk = lanes < $NB))
        push!(body.args, :(yblk = vload($V, yp + dboff * $sz, mblk)))
        push!(body.args, :(xblk = vload($V, xp + dboff * $sz, mblk)))
        for c in 1:NB
            push!(body.args, :(acd = vload($V, Ap + (dboff + $(c - 1) * lda) * $sz, mblk)))
            push!(body.args, :(yblk = vifelse(lanes <= $(c - 1), muladd($(Symbol(:xj, c)), acd, yblk), yblk)))
            push!(body.args, :($(Symbol(:d, c)) = vifelse(lanes < $(c - 1), muladd(acd, xblk, $(Symbol(:d, c))), $(Symbol(:d, c)))))
        end
        push!(body.args, :(vstore(yblk, yp + dboff * $sz, mblk)))
    else
        _symv_diag_vectors!(body, W, V, sz, NB, true, :dboff)
    end
    for c in 1:NB
        push!(body.args, :(unsafe_store!(yp, muladd(α, sum($(Symbol(:d, c))), unsafe_load(yp, dboff + $c)), dboff + $c)))
    end
    push!(body.args, :(return nothing))
    return body
end

# THE TIER IS Literal AND THE CRITERION IS A GATE MARGIN, which is why it cannot be either of the
# other two: a gate margin is not a detected hardware const (so not Derived) and no in-process probe
# can measure it (so not Measured — there is no vendor reference in the process to compare against).
#
# What IS derivable bounds the shape: equal-width column blocks of a triangle carry work shares
# nblk, nblk-1, …, 1, so the heaviest is `2/(nblk+1)` — 22% at eight, which caps any speedup at 4.5x
# and therefore covers six workers with room over. Beyond that a larger nblk buys nothing, because
# the ceiling is DRAM bandwidth (the note at `_symv_simd_cols!` has 1-core symv at 0.65 of a
# same-bytes read stream, so six cores reach the wall near 2-3x), and it costs more fold.
#
# Measured fold tax at n=4096, blocked/plain, paired A-B-B-A, Chairmarks median of three rounds,
# arms agreeing to rel 3e-15 — the fleet evidence a Literal owes:
#     nblk   32      16      8       4       2
#     tax    1.0087  1.0079  1.0068  1.0051  1.0023
# TWO ANNOTATIONS, TWO LINTS, AND THEY CANNOT SHARE A LINE. `# PDM:` feeds test/knob_registry.jl,
# whose syntax is strictly `# PDM: <Tier> — <one line>` with the tier word standing alone;
# `# req8-ok:` feeds test/req8_lint.jl, which looks only on the literal's own line or THE LINE
# DIRECTLY ABOVE IT. `# PDM: Literal, req8-ok — …` satisfies NEITHER — not a parseable tier for the
# first, not an annotation for the second — and each lint has now been broken once, in opposite
# directions, by trying to say it in one place. Hence the ordering below: PDM first, req8-ok last.
# PDM: Literal — one value suits every µarch: the shape bound 2/(nblk+1) is arithmetic, and the fold tax table above is flat across nblk on all three boxes. | tune: n/a — a gate margin, not measurable in-process
# req8-ok: the criterion is a GATE MARGIN — not a detected hardware const and not measurable by an in-process probe; the shape bound is arithmetic and the fold-tax table above is the fleet evidence.
const _SYMV_NBLK = 8

"""
    _symv_nblk(n, ::Type{T}) -> Int

How many COLUMN BLOCKS the fixed symv grid has, and 1 means "no grid at all". A function of `(n, T)`
alone, which is the whole point: the grid fixes the order the partial `y` vectors fold in, so if it
depended on the worker count then `set_num_threads` would change the answer.

THE RESIDENCY CUT IS WHAT KEEPS THE SERIAL GATE GREEN, and that is a less obvious requirement than it
sounds. Threading symv needs the blocked-and-folded form on EVERY path, because a caller that loses
the pool claim runs serially and must return the winner's bits (req#11; the divergence shipped once,
`6940a2d3`). So the fold is paid at ONE thread, on every call, and it lands on the SERIAL gate.

Past roughly 2x L3 the sweep is deep-DRAM bound and symv's serial gate sits at parity — 0.995 on
Zen4 and 1.000 on Zen3 at n=4096 — so `0.995 / 1.0023` rounds to 0.99 and even the cheapest
grid turns two green cells red. Returning 1 there means block 1 writes `y` directly and no notepad is
ever touched: bit-for-bit AND cycle-for-cycle the unblocked kernel. Within the cut there is about 1%
of margin (1.01 Zen4, 1.012 Zen5, Zen3 already red at 0.987) and the tax measures as
noise.

The `2x` is slack over a residency boundary, the same shape as `_GEMVN_MINNER_MAXA`'s `4 * _L3_BYTES`
and `_gemvn_minner_np`'s `2 * _L2_BYTES`. n=2048 F64 is a 16.8 MiB triangle against a 16 MiB L3 and
must stay IN; n=4096 is 67 MiB and must stay out.
"""
@inline function _symv_nblk(n::Int, ::Type{T}) where {T}
    tri = (n * n * sizeof(T)) >> 1
    # BOTH ENDS, and the lower one is the easier mistake. Below the pool's own admission floor no
    # worker count can ever be granted, so a grid there is pure fold with nothing to pay for it — at
    # n=64 the fold is ~224 elements against 2048 of work, an 11% tax on a kernel that will never
    # thread. `_L1_MT_MIN` is the floor `_l1_workers` applies, and both it and `tri` are functions of
    # `(n, T)`, so keying on it leaves the grid thread-count independent exactly as req#11 needs.
    tri < _L1_MT_MIN && return 1
    # STRICT `<`, like `_axpy_simd!`'s residency arms: a triangle whose size EQUALS the bound behaves
    # as non-resident, and the equality is hit exactly — a 32 MiB L3 puts F64 n=4096 at precisely
    # `2 * _L3_BYTES`, which is the cell this cut exists to keep out.
    tri < 2 * _L3_BYTES || return 1
    return _SYMV_NBLK
end

# Block `b` of that grid, as a half-open column range `[j0, j1)`, zero-based. Rounded to whole `NB`
# panels so a block is never cut mid-panel: the ragged tail falls to the last NON-EMPTY block, exactly
# as the unsplit sweep does, which keeps the per-element arithmetic the same as the serial blocked
# form. Rounding up to whole panels means the cover can run out of columns early — n=200 with NB=8
# gives `cb = 32` and only 7 of 8 blocks are inhabited — so `(0, 0)` is a normal return, not an edge
# case, and a worker holding only empty blocks does nothing. That costs a little parallelism and keeps
# the block-to-column map a function of `(b, nblk, n, NB)` alone, which is what req#11 needs.
@inline function _symv_cols(b::Int, nblk::Int, n::Int, NB::Int)
    cb = max(NB, cld(cld(n, nblk), NB) * NB)
    j0 = (b - 1) * cb
    j0 >= n && return (0, 0)
    return (j0, b == nblk ? n : min(n, b * cb))
end

# ⛔ SPLITTING symv INTO SME gemv-N AND gemv-T OVER A BLOCK COVER IS A WASH. It is the obvious move
# once trmv has `_trmv_split!`: every off-diagonal block `A[R,C]` feeds y twice — `y[R] += A[R,C]·x[C]`
# and `y[C] += A[R,C]ᵀ·x[R]` — all contributions read the original x, so any order is legal and no
# accumulator is needed. Correct to 1e-15, and measured against this kernel, best block edge per size:
#
#     n        128   200   256   512  1000  1024  2048
#     cover   0.58  0.93  1.06  0.95  0.92  0.91
#
# Three things cancel the rate gain, and the first is the one that decides it: the cover reads each
# block TWICE, once per direction, because the two kernels are separate calls. That doubles the bytes
# at exactly the rate SME buys back. On top of that the gemv-T half of a block sits below
# `_SME_GEMVT_MINM` whenever the block is small, so it runs on NEON, and the diagonal blocks stay on
# this kernel whatever the edge — their work is `n * edge / 2` and a smaller edge only moves the cost
# into more cover calls.
#
# So the route needs ONE kernel that reads a block and produces both products, not two calls over it.
# Until that exists, this fused per-column form is the faster shape.
@inline _symv_simd!(up::Bool, n::Int, α::T, A, x, y, mrp::Val{MRP} = Val(_SYMV_MR)) where {T <: BlasReal, MRP} =
    _symv_simd_cols!(up, n, α, A, x, y, 0, n, mrp)

# The rows a column block `[j0, j1)` can write. Lower storage scatters DOWN from the diagonal, upper
# scatters UP to it, and nothing outside this range is touched — which is what lets the fold and the
# zeroing skip most of the notepad instead of sweeping all of `n` per block.
@inline _symv_rows(up::Bool, n::Int, j0::Int, j1::Int) = up ? (1, j1) : (j0 + 1, n)

"""
    _symv_blocked!(up, n, α, A, x, y, nblk) -> y

symv over the fixed block grid, folded in BLOCK order. Once `_symv_nblk` returns more than one this
is THE form, at every thread count including one — that is exactly what makes the threaded path and
the lost-claim fallback agree bit for bit, and `nblk == 1` collapses it to the unblocked kernel with
no notepad touched at all.

Block 1 accumulates straight into `y`: nothing else writes `y` while it runs, and under lower storage
it is the block spanning all `n` rows, so this also avoids the largest notepad. Blocks 2..nblk reuse
ONE arena notepad, zeroing and folding only the rows `_symv_rows` says they can reach.

The fold order is `y`, then block 2, then block 3 … which is why the threaded driver must fold in the
same block order rather than by worker.
"""
function _symv_blocked!(up::Bool, n::Int, α::T, A, x, y, nblk::Int) where {T <: BlasReal}
    NB = _symv_nb(T)
    j0, j1 = _symv_cols(1, nblk, n, NB)
    j1 > j0 && _symv_simd_cols!(up, n, α, A, x, y, j0, j1)
    nblk <= 1 && return y
    # NOTHING ESCAPES: `z` is handed to `_symv_simd_cols!`, which only reads it through a raw pointer
    # and writes it, and the fold below consumes it inside the same block. No closure, no return.
    @scope arn begin
        z = borrow!(arn, T, n)
        GC.@preserve y begin
            yp = _ptr(y)
            for b in 2:nblk
                jb0, jb1 = _symv_cols(b, nblk, n, NB)
                jb1 > jb0 || continue
                lo, hi = _symv_rows(up, n, jb0, jb1)
                @inbounds for i in lo:hi
                    z[i] = zero(T)
                end
                _symv_simd_cols!(up, n, α, A, x, z, jb0, jb1)
                @inbounds for i in lo:hi
                    unsafe_store!(yp, unsafe_load(yp, i) + z[i], i)
                end
            end
        end
    end
    return y
end

# `[j0, j1)` IS THE COLUMN BAND THIS CALL OWNS, and `n` stays the WHOLE matrix order — the panel
# kernels sweep rows outside the band (every column of a symmetric matrix touches `y` above and below
# its diagonal), so the band bounds the columns read and never the rows written. That is also why a
# threaded symv needs a private `y` per block rather than a disjoint slice of the real one.
@inline function _symv_simd_cols!(
        up::Bool, n::Int, α::T, A, x, y, j0::Int, j1::Int, ::Val{MRP} = Val(_SYMV_MR)
    ) where {T <: BlasReal, MRP}
    # NB must not exceed the vector width: the panel kernels handle the NB×NB diagonal block as ONE
    # masked vector (`lanes < NB`). NB=8 on W=4 (AVX2 F64) silently truncated the block → WRONG RESULTS
    # (latent bug caught by CI's AVX2 runner lottery; W and _SYMV_NB are consts, so this folds statically).
    #
    # ⛔ LOWERING NB IN THE DRAM REGIME: MEASURED AND FALSIFIED 2026-09-11. NB is monotonically
    # best-at-the-cap, and by a wide margin — Zen4, gate-exact, all values verified against a
    # dense symmetric reference, relative to NB=8:
    #     n=2048   NB=1 0.408   NB=2 0.621   NB=4 0.813   NB=8 1.000
    #     n=4096   NB=1 0.453   NB=2 0.634   NB=4 0.830   NB=8 1.000
    # The motivating observation was real but its explanation was not: at n=4096, both out of L3,
    # Zen3 (NB=4) sits at 0.985 of a same-bytes `asum` read stream while Zen4 (NB=8) sits at
    # 0.652, which looked like "fewer concurrent streams win out of L3"
    # ([[pureblas-dram-stream-count]]). It is not causal — forcing NB=4 on Zen4 makes it WORSE,
    # not better. NB is not merely a stream count: it is how many columns share one pass over x and y,
    # so halving it doubles the x/y loads per element of A. That traffic is L1/L2, which is why it is
    # invisible in a DRAM roofline comparison and yet dominates here.
    # The Zen3-vs-Zen4 gap therefore remains UNEXPLAINED, and both NB and MR are at their
    # measured optima. Do not re-chase stream count.
    NB = _symv_nb(T)
    GC.@preserve A x y begin
        base = pointer(A); xp = _ptr(x); yp = _ptr(y); lda = stride(A, 2); sz = sizeof(T)
        jb = j0
        while jb + NB <= j1                                 # full column panels (unified kernel)
            if up
                _symv_upperpanel!(jb + NB, α, base + jb * lda * sz, lda, xp, yp, Val(MRP), Val(NB))
            else
                _symv_lowerpanel!(n - jb, α, base + (jb + jb * lda) * sz, lda, xp + jb * sz, yp + jb * sz, Val(MRP), Val(NB))
            end
            jb += NB
        end
        @inbounds while jb < j1                             # last partial panel: naive full column
            axj = α * unsafe_load(xp, jb + 1)
            colp = base + jb * lda * sz                     # A[0,jb]
            ajj = unsafe_load(colp + jb * sz)               # A[jb,jb]
            if up
                s = _symv_col!(jb, axj, colp, xp, yp)
            else
                s = _symv_col!(n - 1 - jb, axj, colp + (jb + 1) * sz, xp + (jb + 1) * sz, yp + (jb + 1) * sz)
            end
            unsafe_store!(yp, unsafe_load(yp, jb + 1) + axj * ajj + α * s, jb + 1)
            jb += 1
        end
    end
    return y
end

# y := α·A·x + β·y, A symmetric (`up` ⇒ upper triangle stored). Real dense → fused SIMD; else generic.
# ── symv by blocks, so the off-diagonal can reach the matrix unit ───────────────────────────────
#
# THIS ONE IS A TRADE, NOT A ROUTING OVERSIGHT, and that is worth stating because the two look alike.
# `_symv_simd!` reads each stored element ONCE and accumulates both directions from it — the classic
# symmetric structure, and the reason its traffic is already minimal. Splitting an off-diagonal block
# into a gemv-N and a gemv-T so both can reach SME reads that block TWICE. It wins anyway, because
# the bandwidth it unlocks is worth more than the second pass:
#
#     n            192    256    320    384    512    768   1000   1024
#     split/simd  0.94x  1.03x  1.15x  1.40x  1.77x  2.52x  2.92x  2.97x
#
# Only the OFF-DIAGONAL is split. The diagonal block stays on `_symv_simd!`: it is symmetric, so a
# gemv of it would be wrong, and it is small enough that the fused kernel is the right tool.
#
#   upper, column block J:  rows above are I = 1:jb     lower:  rows below are I = jb+w+1:n
#     y[I] += a*A[I,J] *x[J]   (gemv-N)     y[J] += a*A[I,J]'*x[I]   (gemv-T)
#
# `_tri_scat!`/`_tri_scatT!` ask SME and keep their SIMD drivers as the fallback, so a block the
# predicate declines is still computed — just on the path it would have used anyway.
function _symv_split!(up::Bool, n::Int, α::Float64, A, x, y)
    nb = _SYMV_SME_NB
    @inbounds begin
        jb = 0
        while jb < n
            w = min(nb, n - jb)
            J = (jb + 1):(jb + w)
            if up
                if jb > 0
                    I = 1:jb
                    Av = view(A, I, J)
                    _tri_scat!(view(y, I), Av, view(x, J), α)
                    _tri_scatT!(view(y, J), Av, view(x, I), α)
                end
            else
                if jb + w < n
                    I = (jb + w + 1):n
                    Av = view(A, I, J)
                    _tri_scat!(view(y, I), Av, view(x, J), α)
                    _tri_scatT!(view(y, J), Av, view(x, I), α)
                end
            end
            _symv_simd!(up, w, α, view(A, J, J), view(x, J), view(y, J))
            jb += w
        end
    end
    return y
end

# Block width for the split above. Measured at n=1000, best of (32, 64, 128, 256) at every size from
# 192 up; 128 wins or ties everywhere, and it is also the width at which an off-diagonal block is
# tall enough for the gemv predicates to admit it early.
# PDM: Literal — a block width for a decomposition, not a hardware knob: it sets how many columns share one pass over x and y in the split, and 128 measured best or tied at every size swept. | tune: candidate, (32,64,128,256)
const _SYMV_SME_NB = @load_preference("symv_sme_nb", 128)::Int   # req8-ok: swept, see the table above
# The n below which the fused single-pass kernel still beats the split. Placed one step above the
# measured break-even (256 ties, 320 wins by 15%) so a caller with its own cache traffic does not
# land on the crossing — the same margin lesson the SME in-place cap records. INERT without SME.
# PDM: Measured — where a single-pass symmetric kernel stops beating a two-pass split that reaches the matrix unit; the arms are structurally different and no cache size predicts the crossing. | tune: none — orphaned; sweep n
const _SYMV_SME_MIN = @load_preference("symv_sme_min", _SME_F64 ? 384 : typemax(Int))::Int

function _symv!(up::Bool, n::Integer, α::Number, A, x, incx::Integer, β::Number, y, incy::Integer)
    _scale_y!(Int(n), β, y, incy)
    _exactzero(α) && return y
    if _l2_simd_ok(A, x, y, incx, incy)
        if eltype(A) === Float64 && Int(n) >= _SYMV_SME_MIN
            return _symv_split!(up, Int(n), Float64(α), A, x, y)
        end
        # THE BLOCKED FORM IS THE ONLY FORM wherever the grid exists, which is what req#11 needs: the
        # threaded path, this serial entry and the lost-claim fallback all fold in the same block
        # order. `_symv_nblk` returns 1 where the serial gate cannot afford the fold, and there this
        # collapses to the unblocked kernel untouched.
        nb = _symv_nblk(Int(n), eltype(A))
        αT = convert(eltype(A), α)
        nw = nb > 1 ? _symv_workers(Int(n), nb, eltype(A)) : 1
        if nw > 1
            GC.@preserve A x y _symv_threaded!(
                up, Int(n), αT, pointer(A), stride(A, 2), _ptr(x), _ptr(y), nb, nw
            )
            return y
        end
        return _symv_blocked!(up, Int(n), αT, A, x, y, nb)
    end
    sx = _start(Int(n), incx); sy = _start(Int(n), incy)
    s0 = zero(_et(A)) * zero(_et(x))
    @inbounds for j in 1:n
        tmp = α * _ld(x, sx + (j - 1) * incx)
        s = s0
        rng = up ? (1:(j - 1)) : ((j + 1):n)
        for i in rng
            aij = A[i, j]
            _st!(y, sy + (i - 1) * incy, _ld(y, sy + (i - 1) * incy) + tmp * aij)
            s += aij * _ld(x, sx + (i - 1) * incx)
        end
        _st!(y, sy + (j - 1) * incy, _ld(y, sy + (j - 1) * incy) + tmp * A[j, j] + α * s)
    end
    return y
end

# y := α·A·x + β·y, A Hermitian (`up` ⇒ upper stored; A[j,i]=conj(A[i,j]); diagonal taken real).
# Dense unit-stride complex operands take `_hemv_cmplx!` below; every other input takes the generic
# loop in `_hemv!`, which is correct for real element types too.
# Fused hemv column-segment kernel: over L complex of A-column ap (with x-segment xp, y-segment yp),
# does y += tmp·a (complex axpy, swap-pairs) AND accumulates s += conj(a)·x (interleaved products),
# reading a ONCE. Returns (sr, si) = the conj-dot. tmp = α·x[j] (complex scalar).
@generated function _hemv_col_cmplx!(L::Int, tmpr::T, tmpi::T, ap::Ptr{T}, xp::Ptr{T}, yp::Ptr{T}) where {T <: BlasReal}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    return quote
        tmprv = $V2(tmpr); tmpsgn = $V2($(Expr(:tuple, (iseven(l) ? :(-tmpi) : :tmpi for l in 0:(2W - 1))...)))
        pacc = zero($V2); qacc = zero($V2); i = 0
        while i + $W <= L
            o = i * 2 * $sz; av = vload($V2, ap + o)
            yv = vload($V2, yp + o)
            yv = muladd(av, tmprv, yv); yv = muladd(shufflevector(av, Val($swp)), tmpsgn, yv)
            vstore(yv, yp + o)
            xv = vload($V2, xp + o)
            pacc = muladd(av, xv, pacc); qacc = muladd(av, shufflevector(xv, Val($swp)), qacc)
            i += $W
        end
        pr, pi = _deint_cmplx(pacc); qr, qi = _deint_cmplx(qacc)
        sr = sum(pr) + sum(pi); si = sum(qr) - sum(qi)          # conj(a)·x = (ar·xr+ai·xi) + i(ar·xi−ai·xr)
        while i < L
            j2 = 2i
            ar = unsafe_load(ap, j2 + 1); ai = unsafe_load(ap, j2 + 2)
            xr = unsafe_load(xp, j2 + 1); xi = unsafe_load(xp, j2 + 2)
            unsafe_store!(yp, unsafe_load(yp, j2 + 1) + tmpr * ar - tmpi * ai, j2 + 1)
            unsafe_store!(yp, unsafe_load(yp, j2 + 2) + tmpr * ai + tmpi * ar, j2 + 2)
            sr += ar * xr + ai * xi; si += ar * xi - ai * xr
            i += 1
        end
        return (sr, si)
    end
end

# Blocked off-diagonal rectangle for complex hemv: NB stored columns processed TOGETHER so each x/y
# row-tile is read ONCE across all NB columns (the per-column kernel above re-reads x/y once PER column
# — fine while x,y fit L1, but it collapses when they spill, e.g. n≥1024: measured PB 33→23 GB/s vs
# AOCL's ~38 as n grows). Each A element is still read once, feeding BOTH its column axpy (y += tmp_c·a)
# and its conj-dot (s_c += conj(a)·x_row) — same swap-adjacent idiom as `_hemv_col_cmplx!`. `arp` → the
# rectangle's top-left A element (reals); M rows; `ldc` = A complex column stride; `xrp`/`yrp` → the
# x/y row-segment; `xcp` → x at the NB panel columns. Returns ((sr₁,si₁),…) partial conj-dots per col.
# A-stream software prefetch in the blocked rect kernel — AVX2 only (matches `_CGEMVN_PF`: the narrow
# machine's HW prefetcher can't sustain the NB concurrent A column streams; +192 B prefetch hides the
# DRAM latency that leaves PB below AOCL at n≥2048. AVX-512 boxes don't need it — override via Preference.
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4`
const _ZHEMV_PF = @load_preference("zhemv_pf", _vwidth(Float64) == 4)::Bool
# Prefetch distance in row-tiles (1 tile = W complex = one 64 B line @ W=4). The large-n A read sits
# deep in DRAM (n≥2048 ⇒ A ≫ L3), so hemv wants a longer look-ahead than gemvN's 3 lines to cover the
# ~hundreds-of-cycles DRAM latency; empirical (a latency behaviour, not a datasheet number) — Preference.
# PDM: Literal — prefetch depth in tiles for the Hermitian mat-vec. | tune: candidate
const _ZHEMV_PF_TILES = @load_preference("zhemv_pf_tiles", 8)::Int
@inline _fh_zhemv_pf_tiles() = (f = _FKR_zhemv_pf_tiles[]; f >= 0 ? f : _ZHEMV_PF_TILES)

@generated function _hemv_rect_cmplx!(
        M::Int, arp::Ptr{T}, ldc::Int, xrp::Ptr{T}, yrp::Ptr{T},
        xcp::Ptr{T}, αr::T, αi::T, ::Val{NB}
    ) where {T <: BlasReal, NB}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    body = quote end
    # The prefetch distance is read when the kernel RUNS, once per call: the generator must not read
    # the force-knob Ref, whose value depends on whether `__init__` has run yet.
    _ZHEMV_PF && push!(body.args, :(pfo = _fh_zhemv_pf_tiles() * $(2W * sz)))
    for c in 1:NB                                              # tmp_c = α·x[col_c]; conj-dot accumulators
        push!(
            body.args, quote
                xcr = unsafe_load(xcp, $(2c - 1)); xci = unsafe_load(xcp, $(2c))
                $(Symbol(:cr, c)) = αr * xcr - αi * xci; $(Symbol(:ci, c)) = αr * xci + αi * xcr
                $(Symbol(:crv, c)) = $V2($(Symbol(:cr, c)))
                $(Symbol(:csgn, c)) = $V2($(Expr(:tuple, (iseven(l) ? :(-$(Symbol(:ci, c))) : Symbol(:ci, c) for l in 0:(2W - 1))...)))
                $(Symbol(:pac, c)) = zero($V2); $(Symbol(:qac, c)) = zero($V2)
            end
        )
    end
    loop = quote                                              # one W-complex row-tile, all NB columns
        o = i * 2 * $sz
        yv = vload($V2, yrp + o); xv = vload($V2, xrp + o); xsw = shufflevector(xv, Val($swp))
    end
    for c in 1:NB
        push!(
            loop.args, quote
                av = vload($V2, arp + o + $((c - 1)) * ldc * 2 * $sz)
                yv = muladd(av, $(Symbol(:crv, c)), yv); yv = muladd(shufflevector(av, Val($swp)), $(Symbol(:csgn, c)), yv)
                $(Symbol(:pac, c)) = muladd(av, xv, $(Symbol(:pac, c))); $(Symbol(:qac, c)) = muladd(av, xsw, $(Symbol(:qac, c)))
            end
        )
        # A-stream prefetch, `_fh_zhemv_pf_tiles()` row-tiles ahead per column (`pfo` bytes), like the
        # gemvN panel's _CGEMVN_PF: hides the DRAM latency of the large-n A read.
        _ZHEMV_PF && push!(loop.args, :(_prefetch(arp + o + $((c - 1)) * ldc * 2 * $sz + pfo)))
    end
    push!(loop.args, :(vstore(yv, yrp + o)))
    push!(
        body.args, :(
            i = 0; while i + $W <= M
                $loop; i += $W
            end
        )
    )
    for c in 1:NB                                              # reduce: conj(a)·x = (ar·xr+ai·xi)+i(ar·xi−ai·xr)
        push!(
            body.args, quote
                (prc, pic) = _deint_cmplx($(Symbol(:pac, c))); (qrc, qic) = _deint_cmplx($(Symbol(:qac, c)))
                $(Symbol(:sr, c)) = sum(prc) + sum(pic); $(Symbol(:si, c)) = sum(qrc) - sum(qic)
            end
        )
    end
    rem = quote                                               # scalar row remainder (< W rows), all NB cols
        j2 = 2i; xrr = unsafe_load(xrp, j2 + 1); xri = unsafe_load(xrp, j2 + 2)
    end
    for c in 1:NB
        push!(
            rem.args, quote
                ar = unsafe_load(arp, j2 + 1 + $((c - 1)) * ldc * 2); ai = unsafe_load(arp, j2 + 2 + $((c - 1)) * ldc * 2)
                unsafe_store!(yrp, unsafe_load(yrp, j2 + 1) + $(Symbol(:cr, c)) * ar - $(Symbol(:ci, c)) * ai, j2 + 1)
                unsafe_store!(yrp, unsafe_load(yrp, j2 + 2) + $(Symbol(:cr, c)) * ai + $(Symbol(:ci, c)) * ar, j2 + 2)
                $(Symbol(:sr, c)) += ar * xrr + ai * xri; $(Symbol(:si, c)) += ar * xri - ai * xrr
            end
        )
    end
    push!(
        body.args, :(
            @inbounds while i < M
                $rem; i += 1
            end
        )
    )
    push!(body.args, Expr(:return, Expr(:tuple, (Expr(:tuple, Symbol(:sr, c), Symbol(:si, c)) for c in 1:NB)...)))
    return body
end

# Complex hemv panel width: 2 conj-dot Vec{2W} accumulators per column ⇒ 4 physical vector regs/column
# (a Vec{2W} legalizes to 2 regs on both AVX2 and AVX-512). Reserve half the architectural vector regs
# (_NVREG: 16 AVX2 / 32 AVX-512) for accumulators, rest for the x/y/A working set ⇒ AVX2→2, AVX-512→4.
const _ZHEMV_NB = clamp((_NVREG ÷ 2) ÷ 4, 1, 4)

# Complex hemv (A Hermitian, `up` triangle stored, diagonal real): y := β·y + α·A·x. Off-diagonal work
# is done in NB-column panels (`_hemv_rect_cmplx!`, blocked → x/y-traffic-efficient at large n); the tiny
# NB×NB diagonal triangle + real-diagonal term are finished per column (mirrors the reference recurrence).
function _hemv_cmplx!(up::Bool, n::Int, α::Complex{T}, A, x, β::Complex{T}, y) where {T <: BlasReal}
    _scale_y!(n, β, y, 1)                                       # β·y (complex scal via _scal_cmplx_simd!)
    _exactzero(α) && return y
    NB = _ZHEMV_NB; sz = sizeof(T); αr = real(α); αi = imag(α)
    GC.@preserve A x y begin
        Ap = Ptr{T}(pointer(A)); xp = Ptr{T}(_ptr(x)); yp = Ptr{T}(_ptr(y))
        Apc = Ptr{Complex{T}}(pointer(A)); xpc = Ptr{Complex{T}}(_ptr(x)); ypc = Ptr{Complex{T}}(_ptr(y))
        ldc = stride(A, 2)
        jb = 0
        @inbounds while jb + NB <= n                           # full NB-column panels
            if up                                              # rectangle = rows 0:jb-1 (above the block)
                s = _hemv_rect_cmplx!(jb, Ap + jb * 2 * ldc * sz, ldc, xp, yp, xp + jb * 2 * sz, αr, αi, Val(NB))
            else                                               # rectangle = rows jb+NB:n-1 (below the block)
                r0 = jb + NB
                s = _hemv_rect_cmplx!(
                    n - r0, Ap + (r0 + jb * ldc) * 2 * sz, ldc, xp + r0 * 2 * sz, yp + r0 * 2 * sz,
                    xp + jb * 2 * sz, αr, αi, Val(NB)
                )
            end
            for c in 1:NB                                      # NB×NB diagonal triangle + real diagonal, per col
                j = jb + c                                     # 1-based column index
                tmp = α * unsafe_load(xpc, j)
                sc = Complex{T}(s[c][1], s[c][2])
                if up
                    for i in (jb + 1):(j - 1)                  # intra-block strictly-upper rows
                        aij = unsafe_load(Apc, (j - 1) * ldc + i)
                        unsafe_store!(ypc, unsafe_load(ypc, i) + tmp * aij, i); sc += conj(aij) * unsafe_load(xpc, i)
                    end
                else
                    for i in (j + 1):(jb + NB)                 # intra-block strictly-lower rows
                        aij = unsafe_load(Apc, (j - 1) * ldc + i)
                        unsafe_store!(ypc, unsafe_load(ypc, i) + tmp * aij, i); sc += conj(aij) * unsafe_load(xpc, i)
                    end
                end
                ajj = unsafe_load(Ap, ((j - 1) * ldc + (j - 1)) * 2 + 1)     # real(A[j,j])
                unsafe_store!(ypc, unsafe_load(ypc, j) + tmp * ajj + α * sc, j)
            end
            jb += NB
        end
        @inbounds while jb < n                                 # tail columns (< NB): per-column kernel
            j = jb + 1
            tmp = α * unsafe_load(xpc, j)
            L = up ? (j - 1) : (n - j)
            sr = zero(T); si = zero(T)
            if L > 0
                off = up ? (j - 1) * 2 * ldc : ((j - 1) * ldc + j) * 2   # A[1,j] (up) or A[j+1,j] (lo)
                seg = up ? 0 : j * 2                                     # x/y segment start (reals)
                sr, si = _hemv_col_cmplx!(L, real(tmp), imag(tmp), Ap + off * sz, xp + seg * sz, yp + seg * sz)
            end
            ajj = unsafe_load(Ap, ((j - 1) * ldc + (j - 1)) * 2 + 1)     # real(A[j,j])
            unsafe_store!(ypc, unsafe_load(ypc, j) + tmp * ajj + α * Complex{T}(sr, si), j)
            jb += 1
        end
    end
    return y
end

function _hemv!(up::Bool, n::Integer, α::Number, A, x, incx::Integer, β::Number, y, incy::Integer)
    if incx == 1 && incy == 1 && _l2c_ok(A, x, y, incx, incy)
        return _hemv_cmplx!(up, Int(n), convert(eltype(A), α), A, x, convert(eltype(A), β), y)
    end
    _scale_y!(Int(n), β, y, incy)
    _exactzero(α) && return y
    sx = _start(Int(n), incx); sy = _start(Int(n), incy)
    s0 = zero(_et(A)) * zero(_et(x))
    @inbounds for j in 1:n
        tmp = α * _ld(x, sx + (j - 1) * incx)
        s = s0
        rng = up ? (1:(j - 1)) : ((j + 1):n)
        for i in rng
            aij = A[i, j]
            _st!(y, sy + (i - 1) * incy, _ld(y, sy + (i - 1) * incy) + tmp * aij)
            s += conj(aij) * _ld(x, sx + (i - 1) * incx)
        end
        _st!(y, sy + (j - 1) * incy, _ld(y, sy + (j - 1) * incy) + tmp * real(A[j, j]) + α * s)
    end
    return y
end

# ── trmv / trsv (triangular matrix-vector multiply / solve, in-place on x) ──────────────────────
# A is triangular (`up` ⇒ upper stored). `tr` ⇒ operate with op(A)ᵀ; `cj` ⇒ conjugate (op='C').
# `unit` ⇒ unit diagonal (A[j,j] implied 1, not read). Both reduce to per-column kernels: the "N"
# forms are column axpys (reuse `_axpy_simd!`), the "T/C" forms column dots (`_dot_simd`); a scalar
# diagonal multiply (trmv) / divide (trsv). Real dense unit-stride → SIMD; else generic (AD/complex).

# Real-dense unit-stride eligibility for a single in-place vector op.
@inline function _l2v_simd_ok(A, x, incx::Integer)
    T = eltype(A)
    return incx == 1 && T <: BlasReal && eltype(x) === T &&
        _strided1(A) && _dense1(x)
end

@inline function _trmv_simd!(up::Bool, tr::Bool, unit::Bool, n::Int, A, x)
    T = eltype(A)
    GC.@preserve A x begin
        Ap = pointer(A); xp = _ptr(x); lda = stride(A, 2); sz = sizeof(T)
        if !tr                                   # x := A·x  (column axpy)
            if up                                # U,N: j ascending
                @inbounds for j in 1:n
                    cp = Ap + (j - 1) * lda * sz; t = unsafe_load(xp, j)
                    _axpy_simd!(j - 1, t, cp, xp)
                    unit || unsafe_store!(xp, t * unsafe_load(cp + (j - 1) * sz), j)
                end
            else                                 # L,N: j descending
                @inbounds for j in n:-1:1
                    cp = Ap + (j - 1) * lda * sz; t = unsafe_load(xp, j)
                    _axpy_simd!(n - j, t, cp + j * sz, xp + j * sz)
                    unit || unsafe_store!(xp, t * unsafe_load(cp + (j - 1) * sz), j)
                end
            end
        else                                     # x := Aᵀ·x  (column dot)
            if up                                # U,T: j descending
                @inbounds for j in n:-1:1
                    cp = Ap + (j - 1) * lda * sz; xj = unsafe_load(xp, j)
                    s = _dot_simd(j - 1, cp, xp, T)
                    unsafe_store!(xp, (unit ? xj : xj * unsafe_load(cp + (j - 1) * sz)) + s, j)
                end
            else                                 # L,T: j ascending
                @inbounds for j in 1:n
                    cp = Ap + (j - 1) * lda * sz; xj = unsafe_load(xp, j)
                    s = _dot_simd(n - j, cp + j * sz, xp + j * sz, T)
                    unsafe_store!(xp, (unit ? xj : xj * unsafe_load(cp + (j - 1) * sz)) + s, j)
                end
            end
        end
    end
    return x
end

# May `r = inv(d)` stand in for a division by `d`? Only when `r` is a normal number: a subnormal `d`
# has an infinite reciprocal and a huge `d` a subnormal one, and `x * r` is then Inf, NaN or short of
# bits where `x / d` is exact to one rounding. False for `d == 0` and for NaN as well, so those keep
# the division's result.
@inline _rcp_ok(r::T) where {T <: AbstractFloat} = (a = abs(r); (a >= floatmin(T)) & (a <= floatmax(T)))

# The same question for a whole set of real diagonal entries `d`, answered from their exponent bits
# with integer operations only, so the test takes nothing from the floating-point ports the solve
# runs on and has no compare per entry. `acc` starts as all ones; each entry costs one add and one
# and; one bit of `acc` is read at the end. The add maps the top two exponent bits 01 and 10 to a
# set upper bit and 00 and 11 to a clear one, so the result is true exactly when every |d| lies in
# [2^-511, 2^513) for Float64 and [2^-63, 2^65) for Float32. Every reciprocal is then a normal
# number. A zero, subnormal, infinite or NaN entry fails, and so does a normal entry outside that
# range: such a diagonal divides, which costs speed there and no accuracy.
@inline _rcp_screen(acc::U, d::T) where {U <: Unsigned, T <: BlasReal} =
    acc & (reinterpret(U, d) + (one(U) << (8 * sizeof(T) - 3)))
@inline _rcp_screen_ok(acc::U) where {U <: Unsigned} = !iszero(acc & (one(U) << (8 * sizeof(U) - 2)))

# rcp[j] = 1/A[j,j] for j in 1:n; true when the reciprocals may be used (`_rcp_screen_ok`).
@inline function _trsv_rcp_fill!(rcp::Vector{T}, Ap::Ptr{T}, lda::Int, n::Int) where {T}
    sz = sizeof(T); acc = typemax(Base.uinttype(T))
    @inbounds @simd ivdep for j in 1:n
        d = unsafe_load(Ap + (j - 1) * (lda + 1) * sz)
        rcp[j] = inv(d)
        acc = _rcp_screen(acc, d)
    end
    return _rcp_screen_ok(acc)
end

@inline _rcp_at(::Nothing, ::Int) = nothing
@inline _rcp_at(rcp::Vector, j::Int) = pointer(rcp, j)

@inline function _trsv_simd!(up::Bool, tr::Bool, unit::Bool, n::Int, A, x)
    T = eltype(A)
    rcp = _trsv_rrcpbuf(T)
    GC.@preserve A x begin
        Ap = pointer(A); xp = _ptr(x); lda = stride(A, 2); sz = sizeof(T)
        # Take the divide OFF the sequential substitution critical path (see _TRSV_RRCP64 above): the
        # reciprocals are independent of each other, so they pipeline. `userc` is decided once per
        # call and is loop-invariant, so the in-loop ternary predicts perfectly / unswitches. It is
        # false, and every column divides, when `_rcp_screen_ok` rejects the diagonal.
        userc = !unit && n <= length(rcp) && _trsv_rcp_fill!(rcp, Ap, lda, n)
        if !tr                                  # solve A·x = b  (column axpy, subtract)
            if up                                # U,N: back-substitution, j descending
                @inbounds for j in n:-1:1
                    cp = Ap + (j - 1) * lda * sz
                    unit || unsafe_store!(
                        xp, userc ? unsafe_load(xp, j) * rcp[j] :
                            unsafe_load(xp, j) / unsafe_load(cp + (j - 1) * sz), j
                    )
                    _axpy_simd!(j - 1, -unsafe_load(xp, j), cp, xp)
                end
            else                                 # L,N: forward, j ascending
                @inbounds for j in 1:n
                    cp = Ap + (j - 1) * lda * sz
                    unit || unsafe_store!(
                        xp, userc ? unsafe_load(xp, j) * rcp[j] :
                            unsafe_load(xp, j) / unsafe_load(cp + (j - 1) * sz), j
                    )
                    _axpy_simd!(n - j, -unsafe_load(xp, j), cp + j * sz, xp + j * sz)
                end
            end
        else                                     # solve Aᵀ·x = b  (column dot)
            if up                                # U,T: forward, j ascending
                @inbounds for j in 1:n
                    cp = Ap + (j - 1) * lda * sz
                    t = unsafe_load(xp, j) - _dot_subst(j - 1, cp, xp, T)
                    unit || (t = userc ? t * rcp[j] : t / unsafe_load(cp + (j - 1) * sz))
                    unsafe_store!(xp, t, j)
                end
            else                                 # L,T: back, j descending
                @inbounds for j in n:-1:1
                    cp = Ap + (j - 1) * lda * sz
                    t = unsafe_load(xp, j) - _dot_simd(n - j, cp + j * sz, xp + j * sz, T)
                    unit || (t = userc ? t * rcp[j] : t / unsafe_load(cp + (j - 1) * sz))
                    unsafe_store!(xp, t, j)
                end
            end
        end
    end
    return x
end

# triangular block size for blocked trmv/trsv: the NB×NB diagonal block is walked per-column while the
# off-diagonal goes through gemv, so the diagonal block must stay L1-resident (NB²·8 ≤ L1 ⇒ NB ≤ √(L1/8)).
# req#8: DERIVED as an L1-residency CLAMP. NOT a flat crossover — the fleet A/B (trmv/trsv N+T, boost-locked)
# shows NB=128 REGRESSES mid-n 3–8% on Zen4 (128²·8 = 128 KB SPILLS the 32 KB L1) while NB=32/64 tie ≤2%;
# so the block is capped at √(L1/8) and shrunk further on a smaller L1. Fleet L1 = 32 KB → √4096 = 64 EXACT
# (no-op vs the old literal); a ≤16 KB-L1 box gets a smaller, still-resident block. `tri_nb` pref pins it.
# PDM: Derived — formula over detected consts: `clamp(_round_dn(isqrt(_L1_BYTES ÷ 8), 16), 16, 64`
const _TRI_NB = @load_preference("tri_nb", clamp(_round_dn(isqrt(_L1_BYTES ÷ 8), 16), 16, 64))::Int
# REAL trsv-T only (complex has its own `_TRI_C_T_UNB` below): unblocked (scalar back/forward-substitution
# dots) up to here, blocked above. req#8: the blocked path offloads the bulk O(n²) off-diagonal work to the
# vectorized gemv-T kernel and only substitutes the NB×NB diagonal per-column, so it wins once n is large
# enough to amortize the gemv-T calls. FLEET A/B (boost-locked, same-process interleaved): the crossover
# MOVES with ISA — AVX2 Zen4 ties at ~512 / Zen3 at ~640 (unblocked wins ≤3% at n≤512, blocked wins 6–40%
# at n≥768), and AVX-512 Zen5 blocks even at n=128 (blk wins 1–6% ≤512). 512 = the fleet MAX crossover:
# it keeps the AVX2 boxes' small-n unblocked optimum (where they'd lose ~3% blocked) while Zen5 still gates
# unblocked ≤512 (no miss, ~1–6% left on the table). Spread is within a size-step ⇒ literal, not a W-formula
# (a formula would inject unmeasured µarch variation). The old 1024 was MISTUNED: it forced the slower
# unblocked path at n=768/1024, and at n=1024 unblocked is a gate MISS on both AVX2 boxes (Zen4 1.03×, Zen3
# 1.09× OB) that blocking FIXES (→0.95/0.87×). `tri_t_unb` pref pins it.
# PDM: Literal — unblocked/blocked crossover for the transpose path; blocking fixes a measured regression above it. | tune: candidate
const _TRI_T_UNB = @load_preference("tri_t_unb", 512)::Int
@inline _fh_tri_t_unb() = (f = _FKR_tri_t_unb[]; f >= 0 ? f : _TRI_T_UNB)
# The order from which a transposed solve takes the blocked path on a machine whose matrix unit
# runs that path's off-diagonal product (`_tri_scatT!`); below it, and on every other machine, the
# fused panel sweep runs. Measured on an Apple part with SME, one thread, Float64, non-unit
# diagonal, time of the fused sweep over the blocked path, upper | lower:
#     n       513    640    768   1000   1024   1500   2048   2100   4096
#     upper  1.04   1.25   1.41   1.65   1.72   1.89   1.73   1.78   1.49
#     lower  0.82   1.05   1.21   1.41   1.55   1.73   1.50   1.33   1.45
# At n <= 512 the blocked path is the per-column kernel and the sweep wins: 0.39 to 0.82.
const _TRSVT_SME_MIN = max(640, _TRI_T_UNB + 1)
#                          trmv-T blocks at _TRI_NB (its unblocked L-form dips mid-n); N forms at _TRI_NB.

# Reciprocal-of-diagonal scratch for REAL trsv (per type; single-thread — no MT here). Same mechanism the
# complex path already ships (see _TRSV_RCP64 / _crecip below): the in-loop scalar DIVIDE sits on the
# sequential substitution CRITICAL PATH — x[j] feeds the next column's axpy/dot — so its ~13.5-cyc Zen4
# latency is fully exposed, ×n columns, while a multiply is ~4. Precompute r[j]=1/diag up front (all
# independent ⇒ pipelined, throughput-bound), then MULTIPLY in the loop. The complex finding that motivates
# this reads: "ztrsv n≤256 was 0.65-0.96 vs OB; ztrmv, SAME axpy but NO divide, gates" — and the real
# Zen4/AOCL split has the same shape (trmv 0.95 worst, trsv 0.88, identical blocking and identical axpy).
# Multiplying by a reciprocal costs one rounding more than the division reference `dtrsv` performs.
# That is accepted for a diagonal whose reciprocals are all normal numbers; a call or diagonal block
# with any other reciprocal divides instead (`_rcp_screen_ok`, tested once per call in `_trsv_rcp_fill!`).
# Size DERIVED, not a literal: `_trsv_blk!` hands the per-column kernel at most max(_TRI_NB, _TRI_T_UNB)
# columns (its unblocked dispatch; diagonal blocks ≤ _TRI_NB elsewhere), and `_trsv!` at most _TRI_NB.
# The `n <= length` guard in `_trsv_simd!` keeps a pinned-larger `tri_t_unb` correct rather than
# out-of-bounds.
const _TRSV_RRCP_N = max(_TRI_NB, _TRI_T_UNB)
# One buffer per thread: trsv writes the diagonal reciprocals into it on every call — see `_l3ws`.
const _TRSV_RRCP64 = Base.OncePerThread{Vector{Float64}}(() -> Vector{Float64}(undef, _TRSV_RRCP_N))
const _TRSV_RRCP32 = Base.OncePerThread{Vector{Float32}}(() -> Vector{Float32}(undef, _TRSV_RRCP_N))
@inline _trsv_rrcpbuf(::Type{Float64}) = _TRSV_RRCP64()
@inline _trsv_rrcpbuf(::Type{Float32}) = _TRSV_RRCP32()
# ── trmv-N's two sweeps: the accumulator, the block size, and the cover crossover ───────────────────
# `_trmv_split!` owns these; the reasoning for the structure is above that function.
# One buffer per thread, grow-only through `_ws_grow!`, so the path allocates only on a thread's
# first call — same ownership and the same barrier as the L3 pools.
const _TRMV_ACC64 = Base.OncePerThread{Vector{Float64}}(() -> Float64[])
const _TRMV_ACC32 = Base.OncePerThread{Vector{Float32}}(() -> Float32[])
@inline _trmv_accbuf(::Type{Float64}) = _TRMV_ACC64()
@inline _trmv_accbuf(::Type{Float32}) = _TRMV_ACC32()
# The diagonal block edge is `_TRI_NB` — the same role it plays in `_trmv_blk!`, an edge that keeps
# one triangular block L1-resident. Measured here: 64 (its value on this machine) beats 128 by 7% at
# n=1024, 12.90 us against 13.83, and both beat 16 and 32, which pay more per off-diagonal call than
# they save on the diagonal.
# Which cover to use. The recursive halving reads the triangle out of order, which costs nothing while
# it is cache-resident and costs 12-20% once it is not; the ascending staircase reads columns in order
# and wins there. Measured: n=2100 recursive 1.56x against staircase 1.37x, n=2560 recursive 1.08x
# against staircase 1.17x. The crossover sits between, at twice L2.
# PDM: Derived — formula over detected consts: `2 * _L2_BYTES`
const _TRMV_SPLIT_RECMAX = @load_preference("trmv_split_recmax", 2 * _L2_BYTES)::Int
# COMPLEX trmv/trsv: the n up to which the unblocked per-column kernel runs; above it the blocked form
# (diagonal blocks of edge `_TRI_NB`, off-diagonal through the complex gemv). The per-column kernel
# re-reads x once per column; the blocked form pays one gemv call per block. N forms: blocked from
# more than two diagonal blocks; T/C forms of trmv: from more than four (trsv T/C has its own
# `_TRI_C_T_UNB`). Time of blocked over unblocked, one thread, same process, U / L triangle:
#              n     96         128        160        256        512        1000
#   trsv N  Zen4  1.00/1.01  0.98/1.09  0.96/0.91  0.94/0.85  0.94/0.84  0.86/0.78
#           Zen3  1.02/1.07  0.95/0.99  0.94/0.93  0.89/0.88      -          -
#   trmv N  Zen4  1.04/1.03  0.99/0.96  0.98/0.94  0.94/0.84  0.92/0.81  0.90/0.80
#           Zen3  1.05/1.08  1.03/0.98  1.00/0.92  0.91/0.89      -          -
#   trmv T  Zen4      -      1.06/0.97      -      1.02/0.89  1.03/0.86  0.95/0.83
#           Zen3      -      1.07/1.08      -      0.98/1.03  0.96/0.96  0.86/0.82
#   trmv C  Zen4      -      1.07/0.98      -      1.01/0.89  1.01/0.93  0.78/0.81
#           Zen3      -      0.99/0.99      -      1.00/1.10  0.99/0.98  0.92/0.91
# An Apple part with two-lane vectors, range over both triangles and two processes: trsv N 0.92-0.99
# (128), 0.89-0.96 (160), 0.84-0.92 (256); trmv N 0.89-0.95 (128), 0.84-0.88 (256); trmv T 0.86-0.93
# (256), 0.82-0.86 (512), 0.80-0.84 (1000); trmv C 0.89-0.92 (256), 0.80-0.83 (1000); at n = 64 and
# 96 the N forms are 1.00-1.08 there as well.
# PDM: Derived — formula over detected consts: `4 * _TRI_NB`, a measured multiple of the L1-resident block edge
const _TRI_C_BLK_MIN = @load_preference("tri_c_blk_min", 4 * _TRI_NB)::Int
# PDM: Derived — formula over detected consts: `2 * _TRI_NB`, a measured multiple of the L1-resident block edge
const _TRI_C_BLK_MIN_N = @load_preference("tri_c_blk_min_n", 2 * _TRI_NB)::Int
# COMPLEX trsv-T unblocked threshold — SEPARATE from real `_TRI_T_UNB` (which the real-only fleet A/B retuned
# to 512). Kept at 1024 (the pre-retune value) so the complex path is byte-unchanged: complex ztrsv-T stays
# unblocked ≤1024 as before. A complex-specific crossover sweep (the AVX2 n=1024–2048 dip noted above) is
# DEFERRED to the parked complex batch; decoupling avoids silently retuning a gated complex op off a real A/B.
# PDM: Literal — complex transpose unblocked/blocked crossover. | tune: candidate
const _TRI_C_T_UNB = @load_preference("tri_c_t_unb", 1024)::Int
@inline _fh_tri_c_t_unb() = (f = _FKR_tri_c_t_unb[]; f >= 0 ? f : _TRI_C_T_UNB)

# Blocked trmv/trsv (real dense): the per-column kernel re-streams x from memory at large n. Block it
# — each diagonal NB×NB block uses the per-column kernel (cache-resident), and the off-diagonal block
# uses the already-fast gemv (reads A once, no re-stream). Processing order keeps x_J unmodified when
# block I needs it. trmv: diagonal-then-gemv(+); trsv: gemv(−)-then-solve. Sub-blocks are contiguous
# views (unit-stride → SIMD gemv via the relaxed _l2_simd_ok).
# Force the column-panel gemv-N (β=1 accumulate) for the tall off-diagonal scatter `y += α·Av·xv`.
# Going through the dispatcher would pick the row-block path (n=NB cols → NB strided streams), which
# thrashes because a sub-block's columns are a full parent-lda apart; so we keep calling a panel
# driver DIRECTLY (also dodging the ~200 ns/call kwarg layer).
# But pick the SAME panel driver the dispatcher would (`_gemv_n_simd!`, minus the row-block branch we
# must avoid): `_gemv_n_paneldrv_minner!` in the mid-n/L3 regime, the old NP=8 panel beyond it. Two
# reasons, and the second is the one that matters here:
#   (a) minner measured ~8–10% faster PB-self at n=512–2048 on Zen4;
#   (b) `_gemvn_minner_np` is **lda-aliasing-aware** — at a way-stride lda it drops the stream count to
#       `min(_L1D_ASSOC, _GEMVN_NP_WIDE)`, whereas the old path's bare `_GEMV_NP = 8` is not. The
#       scatter's A-view inherits the PARENT's lda, and every size in the trmv/trsv gate rows is a
#       power of two, so the aliasing branch is exactly the live case.
# This is why `gemvN` gates while `trmv`/`trsv` missed at the SAME sizes: gemvN got minner, this
# scatter never did. No new tuning constant — `_GEMVN_MINNER` (Derive: datapath-gated, OFF on
# native-512 Zen5) and `_GEMVN_MINNER_MAXA` are reused verbatim from the dispatcher.
# Always the plain NP=8 panel driver — NOT the dispatcher, and NOT minner.
#   • not the dispatcher: at n = NB = 64 columns it would take the row-block path, measured 49.8 GB/s
#     at m=4096 against the panel's 63.5 (−22%), because a sub-block's columns are a full parent-lda
#     apart. That is the original reason this call is direct.
#   • not minner: minner wins on SQUARE mid-n (which is why the dispatcher prefers it there), but the
#     scatter is TALL-SKINNY and it loses at that shape. Measured GB/s, n=64 cols, β=1 accumulate:
#         m=       1024   2048   4096   8192
#       paneldrv  77.58  69.92  63.49  63.29   ← ships
#       minner    74.87  67.78  60.95  62.95
#     Consistent 3–4% for paneldrv at every height. Routing this call through minner (briefly done on
#     a "small PB-self gain" reading of a whole-op sweep) is therefore a small REGRESSION here, and the
#     scatter is 56–58% of blocked trsv's runtime, so it is not free. Shape matters more than the
#     residency window: measure the kernel at the shape the CALLER issues, not at a square one.
#
# ASK SME FIRST. Calling a panel driver directly is what kept this scatter OFF the matrix unit: the
# SME predicate lives in `_gemv!`, one level above, so neither SME gemv could ever be reached from
# trmv/trsv however fast they became. That is the same shape as the route-token failure the arena
# and threading notes record — a capability that reaches one dispatch level and stops above the
# switch that decides.
#
# The direct call stays as the fallback, for the reasons above; only the SME question is added in
# front of it. And the win is larger HERE than on the square shapes the kernel was tuned on, which
# is why the scatter's own shape had to be measured rather than assumed — shipping scatter against
# SME at the same shape, NB columns by m rows:
#
#     NB=64      m=512   1024   2048   4096   8192
#       N form   5.61x  6.36x  8.03x  8.09x  8.46x     (657 -> 819 GB/s)
#       T form   2.73x  3.88x  4.90x  5.17x  5.63x     (349 -> 551 GB/s)
#
# `one(α)` is the beta the predicate is asked about: β=1 is an ACCUMULATE, and the N kernel's
# overlapping tail block is only sound when it stores, so a height that is not a whole number of
# blocks declines there by construction.
#
# ⛔ WHERE trmv's TIME GOES. Read this before restructuring trmv; the obvious targets are dead.
#
# trmv-N upper runs 178 GB/s at n=1024 against Accelerate's 696. The cost divides between the
# diagonal blocks and the off-diagonal scatter, and which half dominates depends on whether the
# matrix still fits in L2. Switching each phase off inside the blocked loop, Float64, NB=128:
#
#     n        diagonal   scatter     both  |  plain gemv on the same matrix
#      512        4.6 us      1.3      8.5  |     2.4 us   883 GB/s    (2.1 MB)
#     1024       10.8         5.3     22.0  |     9.1      924         (8.4 MB)
#     2048       23.9        81.5    123.1  |   250.1      134        (33.6 MB)
#     4096       45.3       463.4    555.8  |  1209.2      111       (134.2 MB)
#
# The right-hand column is the roofline. Above L2 the machine delivers 110-135 GB/s to a plain
# gemv, so the scatter's 210 GB/s at n=2048 already beats streaming the whole matrix once and
# there is nothing left there to take. Below L2 the scatter is the cheaper half and the DIAGONAL
# is the target: `_trmv_simd!` walks one column at a time with a carried dependency, which is the
# constraint described above `_trmv_fused_min`.
#
# Dead ends for the scatter, recorded so they are not re-run:
#
#   * ACCUMULATE MODE. beta=1 against beta=0 on the same panels: 0.91-1.12x. Not it.
#   * PANEL NARROWNESS. A single 960x64 panel runs 631 GB/s and a 960x256 one 770. Not it.
#   * PARTIAL COLUMNS. A gemv over the first 512 of 1024 rows — half of every column — runs 907
#     GB/s, the same as the full matrix. Not it.
#   * BLOCK SHAPE. The recursive split T(m) = T(m/2), square (m/2)² gemv, T(m/2) makes every
#     off-diagonal block square instead of tall and narrow, and measured 189 GB/s against the
#     blocked structure's 180 at n=1024 — 5%, and worse at n=256 and n=512. Not it.
#   * A RESIDENT PANEL IS NOT THE COMPARISON. Re-reading one panel reaches 584-770 GB/s, but its
#     working set is about 1 MB and stays in cache; the sweep reads the triangle once from DRAM.
#
# Widening the window raises the scatter rate (437 -> 635 GB/s at n=1024) but moves work onto the
# slow diagonal, which is why `_TRI_NB` = 128 is worth only 3-12% end to end (n=512 10.2 -> 9.0
# us, n=1024 23.5 -> 22.7, n=2048 123.6 -> 119.2) and is not taken.
#
# The phases do not sum: 10.8 + 5.3 against 22.0 measured together at n=1024. Each phase alone
# owns L2, so part of the difference is cache; how much is interleaving is not established.

@inline function _tri_scat!(yv, Av, xv, α)
    m = size(Av, 1); n = size(Av, 2)
    if _sme_gemv_eligible(eltype(Av), m, n, false, false, Av, xv, yv, 1, 1, one(α))
        return _sme_gemv!(m, n, Float64(α), Av, xv, 1.0, yv)
    end
    return _gemv_n_paneldrv!(m, n, α, Av, xv, yv, one(α), Val(false))
end
# T-form off-diagonal: gemv-T kernel directly (no backend kwarg layer — ~200 ns/call dominated the
# few off-diagonal calls at mid n). y_I += α·Avᵀ·xv  (β=1 accumulate). SME first, same as above.
@inline function _tri_scatT!(yv, Av, xv, α)
    m = size(Av, 1); n = size(Av, 2)
    if _sme_gemvt_eligible(eltype(Av), m, n, true, false, Av, xv, yv, 1, 1)
        return _sme_gemvt!(m, n, Float64(α), Av, xv, 1.0, yv)
    end
    return _gemv_t_simd!(m, n, α, Av, xv, one(α), yv, Val(false))
end

# ── trmv-N as two independent sweeps ───────────────────────────────────────────────────────────────
# x := A·x on a triangular A is the sum of two contributions that BOTH read the original x: the
# diagonal blocks, x_J := A_JJ·x_J, and the strictly-triangular part, a sum of rectangular gemv-N
# blocks. Neither reads the other's output, so the strictly-triangular part can be accumulated into
# a scratch vector in ANY block order and added at the end.
#
# The scratch vector is what buys that freedom, and it is why this does not run in place: an
# off-diagonal block writing into x_J must follow the diagonal block that produced x_J, so in place
# the two kernels have to alternate. Alternating costs 300-660 ns per swap here (n=1024, block edge
# 32 through 256) — at n=1024 the same phases run 22.0 us interleaved and 17.6 us back to back.
# Separating them also lets the diagonal use `_trmv_fused8!`, 1.5-1.7x the column-axpy kernel on
# blocks of 64 and up, and lets the cover use square blocks instead of tall narrow panels.
# Together against the blocked structure: 1.75x at n=512, 1.83x at n=1024, 1.09x at n=4096.
#
# T forms stay blocked. Their diagonal is a column dot, which is not the slow kernel, and the same
# split measured 0.98-1.08x there — not worth a second scratch path.
#
# ⚠ ATTRIBUTE THIS ROUTINE'S TIME BY REMOVING A SWEEP IN SITU, NEVER BY TIMING THE SWEEPS SEPARATELY.
# Timed on their own the two sweeps read 1.74 us each at n=512, which sums to 3.5 against 5.1
# measured together, and the difference is not real: it is the sweeps being warm in a loop that runs
# only one of them. Switching each off inside the body instead — `both - diagonal-only` for the cover
# and `both - cover-only` for the diagonal:
#
#     n        both   cover   diagonal   fill+add+copy
#      512   5.11 us   3.24      1.19        0.10
#     1024  11.79      7.85      2.96        0.20
#     2048  88.67     79.50      4.46        0.42
#
# THE COVER IS THE COST, and increasingly so with n — 63% at n=512 and 90% at n=2048. The diagonal is
# the smaller half at every size. It is also not the entry path (`trmv!` and `_trmv_split!` differ by
# 0.02 us) and not the function structure (each sweep behind its own `@noinline` barrier measures
# 1.00x, so the grouping below buys its win through ORDER alone).
#
# ⛔ INTERLEAVING THE SWEEPS IS 0.55x. The panel above block J and block J's own diagonal read the
# SAME columns of A, so taking them together visits that column range once, and the accumulator makes
# every order legal. It still loses badly — n=512 0.56x, n=1024 0.55x, n=2048 0.75x — because
# alternating the two kernels costs 300-660 ns per swap. The swap binds, not locality.
#
# ⛔ AND A WIDER BLOCK EDGE DOES NOT BUY THE COVER BACK. Fewer, larger cover blocks against a larger
# diagonal is the obvious trade once the cover is known to dominate, and it loses at every size —
# re-swept with the narrow-panel diagonal in place, against `_TRI_NB` = 64:
#
#     n        b=96   b=128   b=192   b=256
#      512     0.86    0.89    0.87    0.73
#     1024     0.85    0.99    0.85    0.76
#     2048     0.88    0.97    0.91    0.90
#
# ⛔ AND THE FUSED KERNEL IS WORTH 3%, NOT THE 2x THE CALL COUNT SUGGESTS. It was PROTOTYPED, not
# reasoned about: the SME gemv-N kernel already loops row blocks outside and columns inside, so making
# it triangular is three lines of IR — start row block b's column loop at `(b+1)*rb` instead of 0, and
# guard for the last block having nothing to its right. That covers the whole strictly-upper part in
# ONE streaming region, replacing every cover call. Correct to 1e-15, and measured against this
# routine, three runs at n=512: 1.03x, 1.03x, 1.04x.
#
# THE CALL OVERHEAD IS REAL AND THE LOCALITY PAYS IT BACK. Seven entries at ~113 ns is about 1.05 us
# of the cover's 3.24, but a fused kernel's row blocks are `rb` rows tall — 64 of them, so 512 B out
# of a 16 KB column stride at n=2048 — while the recursive cover's top block is n/2 rows and reads
# 8 KB per column. Wider row blocks trade that back against a larger diagonal: ng=1 (rb=32) measures
# 0.52-0.93x, ng=2 (rb=64) 0.85-1.11x, ng=4 (rb=128) 0.93-1.02x, all worse as n grows. A hybrid that
# recurses while the block is large and fuses only the small triangles reproduces at 1.03-1.04x too.
#
# So the seven entries are not the headroom they look like, and one fused triangular kernel does not
# pay for its own knob. What is actually left at n=512 is the cover's 283 GB/s against the 883 a plain
# gemv of that footprint reaches, and that gap is NOT the entries — it survives removing them.

# Recursive halving cover. Splits land on a multiple of `nb` so every leftover diagonal block is
# exactly `nb` wide, and the off-diagonal blocks come out square rather than tall and narrow.
function _trmv_cover_rec!(up::Bool, y, A, x, i0::Int, len::Int, nb::Int)
    len <= nb && return
    h = nb * (cld(len, nb) ÷ 2)
    lo = i0:(i0 + h - 1); hi = (i0 + h):(i0 + len - 1)
    α = one(eltype(A))
    if up
        _tri_scat!(view(y, lo), view(A, lo, hi), view(x, hi), α)
    else
        _tri_scat!(view(y, hi), view(A, hi, lo), view(x, lo), α)
    end
    _trmv_cover_rec!(up, y, A, x, i0, h, nb)
    _trmv_cover_rec!(up, y, A, x, i0 + h, len - h, nb)
    return
end

# Column-ordered cover: fixed-width panels walking the triangle in memory order. Past L2 the
# in-order read is what decides, and this beats the recursive cover there.
function _trmv_cover_stair!(up::Bool, y, A, x, n::Int, nb::Int)
    α = one(eltype(A))
    ib = nb
    while ib < n
        if up
            C = (ib + 1):min(ib + nb, n)
            _tri_scat!(view(y, 1:ib), view(A, 1:ib, C), view(x, C), α)
        else
            C = (ib - nb + 1):ib
            _tri_scat!(view(y, (ib + 1):n), view(A, (ib + 1):n, C), view(x, C), α)
        end
        ib += nb
    end
    return
end

function _trmv_split!(up::Bool, unit::Bool, n::Int, A, x)
    T = eltype(A)
    y = _ws_grow!(_trmv_accbuf(T), n)
    @inbounds for i in 1:n
        y[i] = zero(T)
    end
    nb = _TRI_NB                                 # the diagonal block edge, shared with `_trmv_blk!`
    if n * n * sizeof(T) <= _TRMV_SPLIT_RECMAX
        _trmv_cover_rec!(up, y, A, x, 1, n, nb)
    else
        _trmv_cover_stair!(up, y, A, x, n, nb)
    end
    ib = 0
    while ib < n
        m = min(nb, n - ib); J = (ib + 1):(ib + m)
        # NARROW panel, not the `_trmv_fused8!` default. That default picks the wide panel because it
        # touches x fewer times, and switches to `_TRMV_F_DRAM` past 2*L3 at an aliased leading dimension
        # instead. A diagonal block of edge `_TRI_NB` is the OTHER case with no x-traffic advantage to
        # win: its x slice is `_TRI_NB` elements and L1-resident whatever the panel width, so only the
        # ragged-block overhead is left, and the narrow panel carries less of it. Measured on this
        # sweep, b=64: F=4 1823 ns against F=8 2092 at n=512, and 3809 against 4368 at n=1024.
        _trmv_fusedF!(Val(_TRMV_F_DRAM), up, unit, m, view(A, J, J), view(x, J))
        ib += nb
    end
    @inbounds for i in 1:n
        x[i] += y[i]
    end
    return x
end

# ── real trmv: the n at which `_trmv_simd!` hands over (to `_trmv_fused8!` for N, blocked for T) ─────
# DERIVE tier (cache residency), and BYTE-IDENTICAL to the predicate it replaces — see the block comment
# inside `_trmv_blk!` for the A/B that fixed the criterion at HALF L2:
#     n <= NB || 2·n²·sizeof(T) <= _L2_BYTES   ⟺   n <= max(_TRI_NB, isqrt(_L2_BYTES ÷ (2·sizeof(T))))
# (n integer ⇒ n² <= L2/(2s) ⟺ n² <= L2 ÷ (2s) ⟺ n <= isqrt(L2 ÷ (2s)); exact, no float.)
# Fleet: L2 = 1 MiB ⇒ 257 for Float64 / 363 for Float32 (Zen4, Zen5);
#        L2 = 512 KiB ⇒ 182 / 257 (Zen3). `_TRI_NB` (=64 fleet-wide) is the floor.
#
# WHY IT IS A KNOB AND NOT JUST THE FORMULA: the A/B that validated this crossover (f552f13, 2026-07-31)
# PREDATES `_trmv_fused8!` (447c46a, 2026-08-01). Below the threshold the loser was the OLD blocked
# diagonal+tall-scatter structure, which no longer exists on the N path — so the n ≤ threshold side has
# never been re-litigated against the fused kernel. `PUREBLAS_FORCE_trmv_fused_min=0` runs fused8 at every
# n, a huge value runs `_trmv_simd!` at every n, and the crossover can be swept without editing source.
# PDM: Literal — the fused8 arm is used at every n; no residency crossover applies. | tune: candidate
const _TRMV_FUSED_MIN_PREF = @load_preference("trmv_fused_min", nothing)
# Resolved at RUNTIME so the force hook can reach it (a const is baked at load/precompile and cannot be
# forced), but ONCE PER PROCESS, never per call: `_force_knob` reads ENV, and an ENV dictionary lookup in
# a BLAS-2 hot path is itself a regression — the gemv-T m-unroll instrument cost Zen5 gemvT n=64
# 0.959 -> 0.767 with the value unchanged (see `_GEMVT_U_ONCE` above, whose shape this mirrors exactly,
# including being reachable from `trmv!`'s all-paths @noalloc proof). Pin wins over force (PDM: P first).
# ⚠ GATED ON THE PIN, not merely overridden by it. Unpinned, this `OncePerProcess` stays
# reachable from the `gemv!`/`trmv!` @strict_contract, whose AllocCheck proof is ALL-PATHS, and its
# one-time init allocates — one reachable resolver reddens the entire BLAS-2 dogfood item. A pinned
# build must not compile the resolver at all. Mirrors `_measure_gemvt_nc`.
@static if isnothing(_TRMV_FUSED_MIN_PREF)
    # Ref, not OncePerProcess — see `_GEMVN_MINNER_REF`. Seeded with -1, `_force_knob`'s unset sentinel,
    # which the caller below already maps to the derived default.
    const _TRMV_FUSED_MIN_REF = Ref{Int}(-1)
    @inline _trmv_fused_min_raw() = _TRMV_FUSED_MIN_REF[]
else
    @inline _trmv_fused_min_raw() = _TRMV_FUSED_MIN_PREF::Int
end
# < 0 (the unset sentinel from `_force_knob`) ⇒ the derived default.
@inline function _trmv_fused_min(::Type{T}) where {T}
    f = _trmv_fused_min_raw()
    f >= 0 && return f
    # ⚠ FUSED8 AT EVERY n. The old default (`max(_TRI_NB, isqrt(_L2_BYTES ÷ (2·sizeof(T)))) + 1`) sent
    # small n to the unblocked `_trmv_simd!`, and that cut was A/B'd on 2026-07-31 (f552f13) — a DAY
    # BEFORE `_trmv_fused8!` existed (447c46a, 2026-08-01). It was validated against a structure that
    # no longer exists, and never re-litigated against the kernel it now guards.
    # Re-litigated 2026-08-08 by forcing fused8 at every n through the real entry path, all three boxes
    # freq-locked with the achieved clock verified, all arms same-run. trmv gate (min vs OB, vs AOCL):
    #     n=          64     128    256     512    1024   2048   4096
    #   Zen5 before  1.079  0.802  0.985   1.023  1.047  1.072  1.024
    #   Zen5 fused8  1.515  1.052  0.971   1.030  1.049  1.065  0.991
    #   Zen4 before  ~1.08  ~1.09  0.962   0.948  1.05   1.07   ~1.02
    #   Zen4 fused8  1.481  1.132  1.025   1.025  1.020  1.129  0.961
    #   Zen3 before  ~1.15  ~1.10  0.994   0.990  1.04   1.00   0.954
    #   Zen3 fused8  1.460  1.085  0.991   1.016  1.040  1.001  0.966
    # Zen5 n=128 — the worst trmv cell on the fleet — goes 0.802 -> 1.052, and Zen4 n=256/512 and Zen3
    # n=512 all cross from miss to pass. WHY: `_trmv_simd!` walks one column at a time and re-reads AND
    # re-writes the whole x prefix per column (three streams per A element); the fused sweep touches x
    # once per 8 columns. AOCL runs a fused axpyf at exactly these sizes too — but at F=5 in AVX2
    # (`bli_daxpyf_zen_int_5`, resolved through the cntx registration site), so this is NOT "match
    # AOCL's width": we already fuse wider. It is that fusing at all beats the per-column x traffic.
    # Residual, all in the DRAM regime and inside the ~4% run-to-run spread this file records for trmv:
    # n=4096 reads 0.961/0.991/0.966. Tracked; do not conclude from one sweep.
    return 1
end

# The n at which real trmv-N stops taking the fused panel sweep and takes the blocked structure, so
# its tall off-diagonal scatter can go to the SME gemv. Below it the fused sweep still wins: it holds
# eight accumulators across the panel and never materialises a scatter at all, which is cheaper than
# an offload while the triangle is small.
#
# INERT WITHOUT SME by construction — `typemax` leaves every other machine on the byte-identical path
# it has today, so this carries no fleet risk and needs no fleet validation.
#
# Measured on an M6, `_trmv_fused8!` against the blocked structure at the shipped `_TRI_NB`, upper/N,
# both checked against A*x (`bench/probes/sme_trmv_blocked.jl`):
#
#     n          256    512   1000   1024   2048   4096
#     blocked/fused   0.84x  1.07x  1.63x  1.70x  1.71x  1.66x
#
# ⚠ THAT TABLE PRICED AN ARM THAT NO LONGER EXISTS. The structure above this threshold is now
# `_trmv_split!`, not the interleaved blocked one, and it wins at 256 where the old arm lost. Measured
# the same way, `_trmv_split!` against `_trmv_fused8!` on the whole matrix, two runs:
#
#     n        200   208   216   224   232   240   248  |  256   264   272   320   384   448
#     split   0.64  0.67  0.68  0.74  0.73  0.93  0.75  | 1.12  1.14  1.04  1.24  1.40  1.55
#
# The break is sharp and it sits at 4*`_TRI_NB`: that is the first n whose cover has a block big enough
# to be worth an SME entry, with four diagonal blocks under it. Below it the cover is one or two small
# panels and the entries cost more than the structure saves.
# req8-ok: a measured crossover with its table — where a register-blocked fused sweep stops beating a
# matrix-unit offload is not readable off a cache size, and the two paths are structurally different
# kernels rather than one knob.
# PDM: Derived — the first n whose two-sweep cover carries a block worth an SME entry, 4*_TRI_NB, with four diagonal blocks beneath it; the arm above is `_trmv_split!`. Inert (typemax) without SME. | tune: sweep n, upper/N
const _TRMV_SME_MIN = @load_preference("trmv_sme_min", _SME_F64 ? 4 * _TRI_NB : typemax(Int))::Int

@inline function _trmv_blk!(up::Bool, tr::Bool, unit::Bool, n::Int, A, x)
    NB = _TRI_NB
    # Block only once the triangle outgrows L2. Blocking exists to stop the per-column kernel
    # re-streaming x from memory; while A is L2-resident that re-stream is served from L2 and costs
    # little, so the blocking overhead (a gemv call and its bookkeeping per block) is not repaid.
    # The triangle must fit L2 with HEADROOM (hence 2·A <= L2, not A <= L2): x, the output and the
    # streaming share that cache, so a triangle that exactly fills L2 already thrashes it.
    # `A <= L2` alone was fitted on Zen4 and REGRESSED Zen3, where n=256 gives a triangle of exactly
    # 512 KB = its entire L2. Interleaved A/B, 5 fresh processes per arm, alternating arms, separate
    # precompile, variant verified present/absent every round. Ratio vs AOCL (min..max over 5):
    #             ORIGINAL          HALF-L2           verdict
    #   Zen4 128  1.010..1.017      1.169..1.176      BETTER, disjoint
    #   Zen4 256  0.950..0.958      1.021..1.034      BETTER, disjoint   <- was the failing cell
    #   Zen3 128  1.080..1.091      1.115..1.120      BETTER, disjoint
    #   Zen3 256  1.003..1.051      1.011..1.037      overlap  (A <= L2 made this WORSE, disjoint)
    #   both 512..4096                                overlap  (criterion cannot reach them)
    # Sizes the criterion cannot touch overlap on both boxes - the controls are part of the result.
    # DERIVE tier: cache residency over a detected const, validated on both microarchitectures (req#8b).
    # NOT shared with trsv, deliberately: the same sweep gives trsv 1.009 / 0.986 / 0.960 / 0.967, i.e.
    # blocking pays from n≈192 there, because trsv's per-column path carries the serial substitution
    # dependency and is latency-bound, so offloading the off-diagonal to gemv repays much earlier.
    # Two routines, one shape, different crossovers — do not unify them.
    # Same predicate, hoisted into `_trmv_fused_min` so it is forceable — see the note above it.
    n < _trmv_fused_min(eltype(A)) && return _trmv_simd!(up, tr, unit, n, A, x)
    # Upper, not transposed, on the matrix unit: one kernel for the whole triangle. It multiplies
    # the zeros below the diagonal by x as well, and zero times an infinite x[j] is NaN in rows the
    # triangular product keeps finite, so an x that holds an Inf or a NaN does not take it. The sum
    # of magnitudes is finite only when every element is; a finite x whose sum overflows takes the
    # routes below too, which are correct for any x.
    if !tr && up && _sme_trmvu_eligible(eltype(A), n, A, x) && isfinite(_asum_simd(n, x, Float64))
        return _sme_trmvu!(n, unit, A, x, _ws_grow!(_trmv_accbuf(Float64), n))
    end
    # N forms: the fused F=8 panel sweep (see `_trmv_fused8!`) replaces the blocked
    # diagonal + tall-scatter structure. Requires unit-stride columns for the vector loads.
    #
    # ...BUT ONLY BELOW `_TRMV_SME_MIN`. This early return is what kept real trmv-N off the matrix
    # unit entirely: it returns before the blocked structure below, so `_tri_scat!` — and with it the
    # SME gemv it now asks for — was unreachable for exactly the form the gate measures. Witnessed
    # rather than reasoned: trmv-N made ZERO SME calls at every size while trmv-T made 4 to 60.
    if !tr && eltype(A) <: BlasReal && _strided1(A) && _dense1(x) && n < _TRMV_SME_MIN
        # Rows are independent given a copy of the original x, so `_trmvn_threaded!` (gemm.jl) splits
        # them across the pool; `n` and the panel grid are the whole problem's. No SME route is taken
        # below `_TRMV_SME_MIN`, so nothing here needs the SME eligibility decline the T forms have.
        nw = _trmvn_workers(n, eltype(A))
        if nw > 1
            T = eltype(A)
            GC.@preserve A x begin
                @scope arn begin
                    x0 = borrow!(arn, T, n)
                    unsafe_copyto!(pointer(x0), _ptr(x), n)
                    _trmvn_threaded!(n, pointer(A), stride(A, 2), pointer(x0), _ptr(x), up, unit, nw)
                    nothing
                end
            end
            return x
        end
        return _trmv_fused8!(up, unit, n, A, x)
    end
    # At and above that threshold the N form runs as two sweeps over a scratch accumulator rather
    # than the interleaved blocked structure below — see `_trmv_split!`. Float64/Float32 only: the
    # accumulator is a per-thread buffer of a concrete element type.
    if !tr && (eltype(A) === Float64 || eltype(A) === Float32) && _strided1(A) && _dense1(x)
        return _trmv_split!(up, unit, n, A, x)
    end
    # N forms use column-block J so the off-diagonal scatter is a TALL gemv-N (good A locality).
    @inbounds if !tr && up               # U,N: J ascending; tall scatter UP then diag
        ib = 0
        while ib < n
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb)
            ib > 0 && _tri_scat!(view(x, 1:ib), view(A, 1:ib, J), view(x, J), one(eltype(A)))
            _trmv_simd!(true, false, unit, nb, view(A, J, J), view(x, J))
            ib += NB
        end
    elseif !tr && !up                    # L,N: J descending; tall scatter DOWN then diag
        ib = (cld(n, NB) - 1) * NB
        while ib >= 0
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb); je = ib + nb
            je < n && _tri_scat!(view(x, (je + 1):n), view(A, (je + 1):n, J), view(x, J), one(eltype(A)))
            _trmv_simd!(false, false, unit, nb, view(A, J, J), view(x, J))
            ib -= NB
        end
    else
        # T forms: every output element is a dot product against the ORIGINAL x, so with a copy of x
        # any set of columns can be computed independently, and `_trmvt_threaded!` (gemm.jl) splits
        # the columns across the pool. `n` here is the whole problem's: the `_TRI_NB` block grid and
        # each block's gemv-T route come from it, never from a worker's share. An SME-eligible
        # off-diagonal block declines the pool, as `_gemv!` does: the SME gemv-T scratch strip must
        # never grow inside a published job (see `_SME_GEMVT_SCR`).
        nw = _trmvt_workers(n, eltype(A))
        if nw > 1 && !_sme_gemvt_eligible(eltype(A), n, n, true, false, A, x, x, 1, 1)
            T = eltype(A)
            GC.@preserve A x begin
                @scope arn begin
                    x0 = borrow!(arn, T, n)
                    unsafe_copyto!(pointer(x0), _ptr(x), n)
                    _trmvt_threaded!(n, pointer(A), stride(A, 2), pointer(x0), _ptr(x), up, unit, nw)
                    nothing
                end
            end
            return x
        end
        _trmv_tcols!(up, unit, n, A, x, x, 0, n)
    end
    return x
end

# T forms over the output columns `[j0, j0+len)`, 0-based: x[j] := op(A)[:,j]ᵀ·x0. The arithmetic of
# column j is fixed by the `_TRI_NB` block I that holds it and never by `[j0, j0+len)`: a dot over the
# rows of A[I,I] on the far side of the diagonal (the `_trmv_simd!` expression, column by column), then
# a gemv-T over the off-diagonal rows routed from the WHOLE block — `nroute = nb` and `blk` from
# `(rows, nb)` — so a slice of a block folds exactly as the whole block does, provided `j0` and `len`
# are multiples of `_GEMVT_BAND` (the property gemv-T's own column bands rely on) or reach `n`.
#
# With `x0 === x` this is the serial in-place sweep, which is why the direction is fixed: U descending
# and L ascending, by block and by column, read every x[i] before it is overwritten. With `x0` a copy
# of the original x, column ranges can run concurrently: a range writes only its own x[j] and reads x0.
function _trmv_tcols!(up::Bool, unit::Bool, n::Int, A, x, x0, j0::Int, len::Int)
    NB = _TRI_NB
    len > 0 || return x
    j1 = j0 + len
    T = eltype(A); o = one(T)
    GC.@preserve A x x0 begin
        Ap = pointer(A); xp = _ptr(x); x0p = _ptr(x0); lda = stride(A, 2); sz = sizeof(T)
        @inbounds if up                  # U,T: blocks descending; diag(ᵀ) then gemv-T (rows above)
            ib = ((j1 - 1) ÷ NB) * NB
            while ib + NB > j0 && ib >= 0
                nb = min(NB, n - ib); c0 = max(ib, j0); c1 = min(ib + nb, j1)
                for j in c1:-1:(c0 + 1)
                    cp = Ap + (j - 1) * lda * sz; xj = unsafe_load(x0p, j)
                    s = _dot_simd(j - 1 - ib, cp + ib * sz, x0p + ib * sz, T)
                    unsafe_store!(xp, (unit ? xj : xj * unsafe_load(cp + (j - 1) * sz)) + s, j)
                end
                if ib > 0
                    if c1 - c0 == nb             # the whole block: SME first, as `_tri_scatT!` does
                        _tri_scatT!(view(x, (ib + 1):(ib + nb)), view(A, 1:ib, (ib + 1):(ib + nb)), view(x0, 1:ib), o)
                    else
                        _gemv_t_simd!(
                            ib, c1 - c0, o, PtrMatrix{T}(Ap + c0 * lda * sz, ib, c1 - c0, lda), x0p, o,
                            xp + c0 * sz, Val(false), !_gemvt_perscan(ib, nb, T), nb
                        )
                    end
                end
                ib -= NB
            end
        else                             # L,T: blocks ascending; diag(ᵀ) then gemv-T (rows below)
            ib = (j0 ÷ NB) * NB
            while ib < j1
                nb = min(NB, n - ib); c0 = max(ib, j0); c1 = min(ib + nb, j1); be = ib + nb
                for j in (c0 + 1):c1
                    cp = Ap + (j - 1) * lda * sz; xj = unsafe_load(x0p, j)
                    s = _dot_simd(be - j, cp + j * sz, x0p + j * sz, T)
                    unsafe_store!(xp, (unit ? xj : xj * unsafe_load(cp + (j - 1) * sz)) + s, j)
                end
                if be < n
                    if c1 - c0 == nb
                        _tri_scatT!(view(x, (ib + 1):be), view(A, (be + 1):n, (ib + 1):be), view(x0, (be + 1):n), o)
                    else
                        _gemv_t_simd!(
                            n - be, c1 - c0, o, PtrMatrix{T}(Ap + (c0 * lda + be) * sz, n - be, c1 - c0, lda),
                            x0p + be * sz, o, xp + c0 * sz, Val(false), !_gemvt_perscan(n - be, nb, T), nb
                        )
                    end
                end
                ib += NB
            end
        end
    end
    return x
end

# FUSED f-column trmv for the N forms (BLIS `trmv_unf_var2` / `axpyf` shape), F fixed at 8.
#
# Same panel structure as `_trsv_fused8!` below, minus the divide: per panel of F columns, the F
# ORIGINAL x values are read into scalars first (the triangle overwrites them), then ONE fused pass
# over the off-panel rows does F fmas per vector chunk, then the F×F triangle runs in registers.
#
# WHY: the per-column sweep this replaces re-reads AND re-writes the whole x prefix once per column
# — n²/2 loads + n²/2 stores of x against n²/2 loads of A, i.e. 3 streams per A element. F=8 cuts
# the x traffic 8×, to 1.25 streams. That is precisely the fusing factor BLIS's `axpyf` exists for.
# Ordering note: for U,N the triangle must run j ASCENDING with its `x[j] = t·A[j,j]` store in the
# loop, so later columns of the same panel accumulate onto it; L,N mirrors with j descending.
#
# PANEL ALIGNMENT IS THE MIRROR OF trsv's, AND GETTING IT BACKWARDS COSTS THE WHOLE WIN. trmv's
# off-panel update GROWS with panel index (U,N updates rows 1:lo-1), where trsv's SHRINKS. Putting
# the ragged n-mod-8 panel last — the natural loop shape, and what trsv does — would drop the single
# LARGEST update onto a per-column fallback. Anchoring the remainder in the FIRST panel instead puts
# it exactly where the off-panel work is zero, so every panel that does off-panel work is full and
# the ragged fallback disappears entirely (hence no `_axpy_simd!` branch here, unlike `_trsv_fused8!`).
# ⚠ THE LSR ADDRESS CHAIN IS *NOT* THE MECHANISM HERE — BUILT, MEASURED, REVERTED (2026-08-08).
# This kernel has the same defect gemv-T had: LLVM rebuilds c0..c7 into a 7-deep serial `add` chain,
# AND all eight FMAs fold into one accumulator (an 8-deep dependent chain). Both were fixed exactly as
# in `_gemv_t_block!` — bases passed as an opaque NTuple across a @noinline boundary, column sum split
# across two accumulators. Emitted code was verified optimal: 1 vmulpd + 7 vfmadd, eight INDEPENDENT
# base registers, one add in the loop, chain depth 4.
# It did not work. vs AOCL, before -> after, same methodology:
#         n=64          n=128         n=256         n=4096
#   Zen3  1.406→1.244   1.073→1.005   1.001→0.989   0.944→0.954
#   Zen5  1.430→1.252   1.075→1.020   1.001→1.003   0.943→0.935
# n=4096 — the whole target — did not move on either box, and n=64 lost ~12% on BOTH, same direction
# and magnitude, which is too consistent to be drift: the @noinline boundary costs one call per panel
# and at small n the fused pass is too short to amortise it.
# CONCLUSION: the chain limits memory-level parallelism only where MLP is what binds. In gemv-T at L2
# residency it was worth 43%; here at n=4096 it is worth nothing, so whatever caps trmv in the DRAM
# regime is NOT address-generation concurrency. Do not re-apply this fix to trmv without first
# identifying a mechanism that predicts a different outcome.
# ── real trmv (N forms): the fused F-column panel sweep, F a `Val` ──────────────────────────────────
#
# WHY F IS A PARAMETER (it was hardwired at 8). F is the number of CONCURRENT A COLUMN STREAMS, and
# the right number has OPPOSITE SIGNS in the two residency regimes. Measured on this box with a
# pure-load probe (bench/probes/l2_indep_streams.jl, Chairmarks/median), 64 MiB footprint = 4x L3:
#     streams   2      4      5      6      8     12     16
#     GB/s    40.75  41.20  40.62  39.98  34.24  34.68  32.98
# Flat to 6, then a 17% CLIFF at 8. In the L2-resident regime the same probe rises the other way and
# peaks at 8 streams x 4-line bursts. More streams interleave more DRAM row activations and destroy
# row-buffer locality; inside cache there are no row buffers to thrash and extra streams buy
# fill-latency coverage instead.
# This is also exactly what AOCL does: its dtrmv calls `bli_daxpyf_zen_int_5` — F=5, verified by
# `perf record` on the live process — fusing NARROWER than our 8 on an AVX-512 box while shipping
# unused F=16/F=32 kernels. On the curve above, F=5 sits on the plateau and F=8 is over the cliff.
#
# DERIVE tier — with a CONSERVATIVE threshold whose worst case is derived and fleet-measured.
# (An earlier revision of this comment claimed Derive with "no fitted number", which was false; then a
# revision claimed Measure-tier debt. Neither was right. The accounting that IS right:)
#
# THE COSTS BOTH SCALE WITH tri, SO tri CANCELS and the crossover is a pure bandwidth comparison:
#   * wide penalty  (F=8 while DRAM-served) = f · tri · Δ(1/BW),  f = 1 - L3/tri, Δ(1/BW) = 1/BW₈ - 1/BW₄
#   * narrow penalty (F=4 always)           = ¼ · tri / BW_cache
#     because x-traffic(F) = 2·tri/F, so going 8→4 adds ¼·tri of re-touch, and x is L2-resident.
#   ⟹  f* = ¼ / (BW_cache · Δ(1/BW))
#
# FLEET CURVES, Chairmarks/median, each box at 4× its own CCX L3, NATIVE vector width:
#     streams      2      4      6      8     12     16
#     Zen4 GB/s  40.75  41.20  39.98  34.24  34.68  32.98    cliff at 8
#     Zen3 GB/s  40.89  42.60  43.24  42.99  35.66  31.75    cliff at 12
#   Zen4: Δ(1/BW) = 1/34.24 - 1/41.20 = 0.0049 s/GB  ⟹  f* ≈ 0.26
#   Zen3: Δ(1/BW) ≈ -0.0002 (no cliff at 8)          ⟹  f* → ∞, i.e. never switch
#   The formula gets BOTH boxes right, which is the fleet validation req#8(b) asks for.
#
# WHY F = 4 IS DERIVED, NOT FITTED. It is within 1.5% of peak on both boxes (41.20 vs 41.20 on Zen4;
# 42.60 vs 43.24 on Zen3) because the curve is FLAT there — so the choice is insensitive to where each
# machine's cliff falls, and fewer streams cannot provoke row-buffer thrashing by construction. 4 is
# also the largest power of two with that property (the panel needs `n & (F-1)`), and it still
# amortises x-traffic 4×.
#
# WHY θ = ½ IS A BOUND, NOT AN OPTIMUM. f* needs BW_cache and Δ(1/BW) — two measured bandwidths, not
# detected constants — so the OPTIMUM is not computable at compile time. It does not need to be: the
# regret is ONE-SIDED and bounded.
#   * switching too LATE costs nothing (we keep the shape that is already best in-cache);
#   * switching too EARLY costs at most the x-traffic term, ¼·tri/BW_cache ≈ 1-2% of the sweep.
# θ = ½ is above every f* constructible from the fleet curves (0.26 on Zen4, ∞ on Zen3), so it never
# switches early where a cliff exists; and on a machine with NO cliff the worst case is that bounded
# term — MEASURED at 0.2% on Zen3 n=4096 (0.971 with F=4 vs 0.973 with F=8).
# So the constant is chosen by a bounded-worst-case argument over derived quantities and validated on
# the fleet, and the cost of being wrong is stated and measured rather than assumed.
#
# IF A FUTURE HOST HAS A CLIFF BELOW 4 STREAMS this reasoning breaks — the plateau would no longer
# contain F=4 — and the honest response is then a Measure-tier auto-tune over the existing probe
# (`bench/probes/l2_indep_streams.jl`), not a smaller literal. Both knobs are `@load_preference`-backed
# so such a host can be pinned immediately without a release.
@inline function _trmv_fused8!(up::Bool, unit::Bool, n::Int, A, x, x0 = x, r0::Int = 0, r1::Int = n)
    T = eltype(A)
    # Triangle bytes = n(n+1)/2 · sizeof(T). Past L3 the A stream comes from DRAM and the stream count
    # is what limits achieved bandwidth, so drop to the plateau; inside L3 the wider panel wins by
    # touching x fewer times. `_L3_BYTES` is a compile-time const, so this is one comparison.
    tri = (n * (n + 1) ÷ 2) * sizeof(T)
    # MAJORITY-DRAM criterion, not `tri > _L3_BYTES`. The stream-count penalty applies only to the
    # fraction of A actually served from DRAM, which is `1 - L3/tri`. The bare `tri > _L3_BYTES` is
    # far too loose at the boundary and it cost real cells — MEASURED, all arms same-run:
    #                n=2048             n=4096
    #     Zen4   1.137 -> 1.025     0.927 -> 0.970
    #     Zen3   1.009 -> 1.007     0.973 -> 0.971   <- F=8 both times (32 MiB L3): the CONTROL
    #     Zen5   1.245 -> 0.970     0.862 -> 1.039
    # At n=2048 on a 16 MiB L3 the triangle is 16.79 MiB — a ratio of 1.0005, so the DRAM-served
    # fraction is 0.0005, essentially nothing — yet the narrow panel gave up its x-traffic advantage
    # anyway and lost 22% on Zen5. At n=4096 the ratio is 4.0 and the fraction is 0.75.
    # So: switch when MORE THAN HALF the stream is DRAM-served, `1 - L3/tri > 1/2` <=> `tri > 2·L3`.
    # A majority criterion over a derived quantity, not a tuned multiplier: the 2 comes from the 1/2
    # and the fraction comes from cache capacity. Zen3 n=4096 sits exactly AT 2·L3 and keeps F=8,
    # where it measured 0.973 either way — indifferent, so the boundary costs nothing there.
    #
    # AND ONLY AT AN ALIASED LEADING DIMENSION. When `lda * sizeof(T)` is a multiple of the L1 way size,
    # the F column streams of a panel map to one L1 set, and 8 of them plus the x stream exceed its
    # `_L1D_ASSOC` ways; 4 fit. At any other leading dimension the columns spread over the sets and the
    # wide panel keeps its x-traffic advantage in the DRAM regime too. Time of F=4 over F=8, same
    # process, U and L triangles, two runs each (above 1 the wide panel is faster):
    #                n=2896      n=4096      n=5000      n=5792      n=7000
    #     Zen4     1.18-1.27   0.94-1.10   1.08-1.11   1.05-1.10       -
    #     Zen3     1.06-1.14   0.99-1.04   1.02-1.06   0.88-1.19   0.98-1.01
    # Of these only n=4096 is aliased (4096 * 8 bytes is 8 ways of a 32 KiB 8-way L1), and it is the
    # only size where the narrow panel is not behind. Zen5 is not measured at the other sizes; its
    # n=4096 result in the table above is the case this condition keeps.
    narrow = tri > _TRMV_F_SWITCH * _L3_BYTES && (stride(A, 2) * sizeof(T)) % _L1_WAY_BYTES == 0
    return narrow ? _trmv_fusedF!(Val(_TRMV_F_DRAM), up, unit, n, A, x, x0, r0, r1) :
        _trmv_fusedF!(Val(8), up, unit, n, A, x, x0, r0, r1)
end
# Largest power of two on the measured plateau (2-6). 4 rather than 6 because the panel arithmetic
# uses `n & (F-1)` for the ragged first block, which needs F a power of two.
# PDM: Derived — majority criterion: switch once tri > 2*L3. The 2 IS the 1/2. | tune: n/a
const _TRMV_F_DRAM = @load_preference("trmv_f_dram", 4)::Int          # req8-ok: see above
# PDM: Derived — a majority criterion over a derived quantity: switch to the narrow panel once more than half the triangle's stream is DRAM-served, i.e. `1 - L3/tri > 1/2` <=> `tri > 2*L3`; the 2 is the 1/2, and the cache term carries the hardware. | tune: n/a — Derived
const _TRMV_F_SWITCH = @load_preference("trmv_f_switch", 2)::Int      # req8-ok: see above

# Rows `[r0, r1)` (0-based) of `x := op(A)·x`, N forms. `x0` holds the ORIGINAL x; `x` receives the
# result for those rows only, and is read back only at rows it has already written. With `x0 === x`
# and `[r0, r1) = [0, n)` this is the whole serial in-place sweep.
#
# THE ARITHMETIC OF ROW i DEPENDS ON THE PROBLEM AND NEVER ON `[r0, r1)`. Its chain is fixed by the
# panel grid, a function of `(n, F)`: first its own panel's F×F triangle, then one fused
# `muladd` chain of F terms per later panel (U) or earlier panel (L), in panel order. The vector body and
# the scalar remainder both use `muladd`, so a row computes the same bits whether it falls in a full
# vector chunk or in the remainder, and a range boundary may sit at any row.
@inline _trmv_fusedF!(v::Val, up::Bool, unit::Bool, n::Int, A, x) = _trmv_fusedF!(v, up, unit, n, A, x, x, 0, n)

@generated function _trmv_fusedF!(::Val{F}, up::Bool, unit::Bool, n::Int, A, x, x0, r0::Int, r1::Int) where {F}
    cs = [Symbol(:c, k) for k in 0:(F - 1)]
    bs = [Symbol(:b, k) for k in 0:(F - 1)]
    # per-column bases and the F hoisted x values (read from the original x)
    mkc = Expr(
        :block, :($(cs[1]) = Ap + (lo - 1) * lda * sz),
        (:($(cs[k + 1]) = $(cs[k]) + lda * sz) for k in 1:(F - 1))...
    )
    mkb = Expr(:block, (:($(bs[k + 1]) = V(unsafe_load(x0p, lo + $k))) for k in 0:(F - 1))...)
    fused = Expr(
        :block,
        :(o = i * sz; acc = vload(V, xp + o)),
        (:(acc = muladd($(bs[k + 1]), vload(V, $(cs[k + 1]) + o), acc)) for k in 0:(F - 1))...,
        :(vstore(acc, xp + o); i += W)
    )
    # scalar remainder: the same muladd chain as one lane of `fused`
    tail = Expr(
        :block, :(s = unsafe_load(xp, i + 1)),
        (:(s = muladd(unsafe_load(x0p, lo + $k), unsafe_load($(cs[k + 1]) + i * sz), s)) for k in 0:(F - 1))...,
        :(unsafe_store!(xp, s, i + 1); i += 1)
    )
    # Rows [a, b) of one panel. A row count above W that is not a multiple of W ends in one vector over
    # the last W rows: its inputs are loaded before the sweep stores anything and it is stored after the
    # sweep. A lane of it is the chain of `fused`, so a row it shares with the last full step receives
    # the same bits twice. The scalar remainder runs W - 1 dependent chains of F multiply-adds per panel
    # instead; Zen4, upper/N, n = 100: 0.674 cycles per element of the triangle with it, 0.611 without.
    over = Expr(
        :block, :(ot = (b - W) * sz; acct = vload(V, xp + ot)),
        (:(acct = muladd($(bs[k + 1]), vload(V, $(cs[k + 1]) + ot), acct)) for k in 0:(F - 1))...
    )
    sweep = quote
        i = a
        if b - a > W && !iszero((b - a) % W)
            $over
            while i + W <= b
                $fused
            end
            vstore(acct, xp + ot)
        else
            while i + W <= b
                $fused
            end
            while i < b
                $tail
            end
        end
    end
    return quote
        T = eltype(A); W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
        GC.@preserve A x x0 begin
            Ap = pointer(A); xp = _ptr(x); x0p = _ptr(x0); lda = stride(A, 2)
            r = n & $(F - 1); r = r == 0 ? $F : r      # ragged panel FIRST, where off-panel work is 0
            if up                                     # U,N: panels forward from the one holding row r0
                lo = r0 < r ? 1 : r + 1 + ((r0 - r) ÷ $F) * $F
                @inbounds while lo <= n
                    hi = lo == 1 ? r : lo + $(F - 1)
                    a = r0; b = min(r1, lo - 1)
                    if a < b
                        $mkc
                        $mkb
                        $sweep
                    end
                    # F×F triangle, in registers; only the columns that reach a row of the range
                    for j in max(lo, r0 + 1):(lo <= r1 ? hi : 0)
                        cp = Ap + (j - 1) * lda * sz; t = unsafe_load(x0p, j)
                        for i in max(lo, r0 + 1):min(j - 1, r1)
                            unsafe_store!(xp, unsafe_load(xp, i) + t * unsafe_load(cp, i), i)
                        end
                        if r0 < j <= r1
                            unsafe_store!(xp, unit ? t : t * unsafe_load(cp + (j - 1) * sz), j)
                        end
                    end
                    lo = hi + 1
                end
            else                                      # L,N: panels backward from the one holding row r1
                hi = r1 > n - r ? n : n - r - ((n - r - r1) ÷ $F) * $F
                @inbounds while hi > 0
                    lo = hi == n ? n - r + 1 : hi - $(F - 1)
                    a = max(r0, hi); b = r1
                    if a < b
                        $mkc
                        $mkb
                        $sweep
                    end
                    for j in (hi > r0 ? min(hi, r1) : lo - 1):-1:lo
                        cp = Ap + (j - 1) * lda * sz; t = unsafe_load(x0p, j)
                        for i in max(j + 1, r0 + 1):min(hi, r1)
                            unsafe_store!(xp, unsafe_load(xp, i) + t * unsafe_load(cp, i), i)
                        end
                        if r0 < j <= r1
                            unsafe_store!(xp, unit ? t : t * unsafe_load(cp + (j - 1) * sz), j)
                        end
                    end
                    hi = lo - 1
                end
            end
        end
        return x
    end
end


# ⚠ ROW BLOCKING FOR THE n=4096 RESIDUAL: BUILT, MEASURED, FALSIFIED — do not re-chase.
# The hypothesis was x traffic against L1D capacity. The panel-outer sweep re-streams the whole x
# prefix once per 8-column panel, so x costs ~n^2 bytes on top of A, and the fleet looked like a
# textbook capacity story: x at n=4096 is EXACTLY 32 KiB, which is L1D on Zen3 and Zen4 (both of
# which dipped) and fits inside the 48 KiB of Zen5 (which reads 1.209); n=2048 (x = 16 KiB) was
# clean everywhere. The predictor was 5-for-5.
# `_trmv_rb8!` blocked the rows at half of L1D — diagonal sub-triangle through this kernel, the
# off-diagonal rectangle through `_gemv_n_simd!` — which cuts the x re-stream at n=4096 from 512
# panel passes to 2, i.e. recovers essentially ALL of the hypothesised traffic. Measured vs AOCL at
# n=4096, both arms scored against the same cached reference so the reference cancels:
#     Zen3       ON 0.955 | OFF 0.967 | ON again 0.942
#     Zen4  ON 1.006 | OFF 1.002 | ON again 1.006
# No win on either box, and Zen4 shows no dip at all in a clean run — its earlier 0.990 was noise.
# Removing the traffic changed nothing, so CAPACITY IS NOT THE MECHANISM. Neither is set conflict:
# n=2048 has the identical geometry (lda = 16384 B, a multiple of the 4096 B L1 way stride, so all
# 8 panel columns map to one set) and is clean on every box. Both stories are dead.
# What is left is Zen3 n=4096 alone, at ~0.95-0.97 over three runs. Whatever it is, it is not the
# x stream — measure the A side before writing more code.

# FUSED f-column trsv for the N forms (BLIS `trsv_unf_var2` shape), F fixed at 8.
#
# Per panel of F columns: (1) an F×F scalar triangle — dependent chain only F long, not n; (2) ONE
# fused pass over the remaining rows doing F fmas per vector chunk, with the F solved values HOISTED
# into F broadcast registers before the loop. Zero kernel calls in the whole routine.
#
# WHY THIS AND NOT THE BLOCKED PATH. Decomposing blocked trsv showed the off-diagonal scatter is
# 75% (n=512) to 93% (n=4096) of runtime — but a vendor head-to-head at the scatter's own shape has
# our gemv-N BEATING both AOCL and OpenBLAS (77.9/72.5/69.0 GB/s at m=1024). Working the arithmetic
# back through the split: at n=512 our scatter ALONE costs 0.773× AOCL's entire trsv. The deficit was
# never the scatter — it was the 64-long dependent chain in the diagonal solve, which this removes.
# AOCL is BLIS, and BLIS never cache-blocks level-2: its exported symbols are `bli_dtrsv_unf_var1/2`
# over fused `axpyf`/`dotxf`, with no blocked variant at all. This is that structure.
#
# Measured vs the blocked path it replaces (Zen4, freq-locked, upper/N/non-unit F64):
#     n=      256    512   1024   2048   4096
#   ratio    1.01   1.06   1.14   1.07   1.00
#
# THREE EARLIER ATTEMPTS AT THIS REGION FAILED, and the reasons are the design constraints here:
#   • sub-blocking with hand-written update loops — 0.47-0.53×
#   • sub-blocking calling `_axpy_simd!` per column — 0.59-0.66×
#     Both issued ~2n kernel calls where the shipped sweep issues n; entry cost ate the shorter chain.
#     THE FUSED FORM ISSUES ZERO CALLS — that is the whole point, not an optimisation detail.
#   • the same fused loop with the F broadcasts left INSIDE the chunk loop — 0.54-0.62×. Hoisting
#     them into registers took it to 0.71/0.84/1.06 at n=64/128/256. Runtime-bounded inner loops do
#     not get unrolled, so the broadcasts must be written out explicitly.
# Numerics: reassociated vs the per-column sweep; residual-checked, not bitwise.

# ── fully-unrolled REGISTER-RESIDENT tiny-n triangular solve (N and T forms) ──────────────────────
# WHY THIS SHAPE. A tiny trsv is LATENCY-bound and serial: the chain is x₁→x₂→…→x_n, one dependent op
# per column. Measured cost breakdown of `_trsv_simd!` (Zen4, floor-subtracted, 3-term fit
# t = c + a·n + b·n²): c=2.11 ns, a=9.33 ns/COLUMN (~37 cycles), b=0.0675 ns/n² — at n=8 that is
# 92% per-column and 5% arithmetic. `_trsv_fused8!` removes the per-column `_axpy_simd!` calls but its
# triangle still round-trips x through memory (`unsafe_store!`/`unsafe_load` per element, ~5 cycles of
# store-forwarding per hop). Holding x in SCALAR registers removes that last hop.
#
# SCALAR, NOT SIMD, AND THAT IS DELIBERATE. Putting x in one `Vec` would need a lane extract on every
# chain step (the scalar multiplier for column j), which is *on* the critical path. Scalar registers
# also make the kernel **W-INDEPENDENT**, so AVX2 (Zen3, W=4 — the worst cell at 0.743) gets exactly
# the same code as AVX-512. This matches what AOCL does: `dtrsm_LLNU_small` is scalar (10 vmovsd,
# 3 vsubsd, only 4 packed vmovupd), read statically from libflame.so.
#
# The reciprocals are computed UP FRONT and mutually independent, so the divides pipeline instead of
# sitting on the substitution chain — the same fix that turned fused8's U/non-unit shape from 0.69 to
# 1.10. The kernel returns `true` when it solved the system. For a diagonal that `_rcp_screen_ok`
# rejects it returns `false` before its first store, and the caller solves by division. The kernel
# holds no dividing loop of its own: with one in the body, the panel kernels it is inlined into
# measured up to 22% slower on Zen4 for diagonals that pass (trsv U,N at n=24: 119 ns against 98).
# `Expr(:meta, :inline)` is emitted into the body because `@inline` does NOT propagate into a
# `@generated` CodeInfo on Julia 1.12+ (recorded hazard: without it, args pass BY POINTER and the
# caller's accumulators get stack-demoted).
# `rp` is `nothing`, or a pointer to the reciprocals of the diagonal, already screened by the caller:
# the kernel then reads them and neither divides nor tests.
@inline _trsv_reg!(vn::Val, vup::Val, vtr::Val, vunit::Val, A, x) = _trsv_reg!(vn, vup, vtr, vunit, A, x, nothing)
@generated function _trsv_reg!(::Val{N}, ::Val{UP}, ::Val{TR}, ::Val{UNIT}, A, x, rp) where {N, UP, TR, UNIT}
    T = eltype(A)
    sz = sizeof(T)
    xs = [Symbol(:xv_, i) for i in 1:N]
    cs = [Symbol(:cp_, j) for j in 1:N]
    rs = [Symbol(:rc_, j) for j in 1:N]
    body = Expr(:block)
    push!(body.args, :(Ap = pointer(A)), :(xp = _ptr(x)), :(lda = stride(A, 2)))
    for j in 1:N                                   # column base pointers
        push!(body.args, :($(cs[j]) = Ap + $((j - 1) * sz) * lda))
    end
    for i in 1:N                                   # x into registers, once
        push!(body.args, :($(xs[i]) = unsafe_load(xp, $i)))
    end
    if !UNIT && rp !== Nothing
        for j in 1:N
            push!(body.args, :($(rs[j]) = unsafe_load(rp, $j)))
        end
    elseif !UNIT                                   # all reciprocals first: independent ⇒ pipelined
        # One test per call, off the substitution chain and before the first store: `scr` is the
        # `_rcp_screen` word.
        push!(body.args, :(scr = $(typemax(Base.uinttype(T)))))
        for j in 1:N
            push!(body.args, :(dg = unsafe_load($(cs[j]), $j)), :($(rs[j]) = inv(dg)))
            push!(body.args, :(scr = _rcp_screen(scr, dg)))
        end
        push!(body.args, :(_rcp_screen_ok(scr) || return false))
    end
    # Transposing solves the opposite triangle, so the sweep direction keys on `eup` rather than `UP`,
    # and the off-diagonal element is `A[j, i]` — column `i` at offset `j`, so both forms read a
    # column and neither needs a strided load. The diagonal is `A[j, j]` either way, hence the
    # reciprocals above are shared.
    eup = TR ? !UP : UP
    order = eup ? (N:-1:1) : (1:N)
    for j in order
        UNIT || push!(body.args, :($(xs[j]) = $(xs[j]) * $(rs[j])))
        rows = eup ? (1:(j - 1)) : ((j + 1):N)
        for i in rows                              # independent of each other ⇒ pipeline under the chain
            aji = TR ? :(unsafe_load($(cs[i]), $j)) : :(unsafe_load($(cs[j]), $i))
            push!(body.args, :($(xs[i]) = $(xs[i]) - $(xs[j]) * $aji))
        end
    end
    for i in 1:N                                   # store once
        push!(body.args, :(unsafe_store!(xp, $(xs[i]), $i)))
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds GC.@preserve A x begin
            $body
        end
        return true
    end
end

# Largest n solved by the fully-unrolled register-resident kernel.
# PDM: P = `@load_preference`; D = DERIVED from the SCALAR FP REGISTER FILE.
# Criterion: x must be REGISTER-RESIDENT, so n cannot exceed the architectural scalar FP register
# file — 16 xmm on x86-64, UNIFORM across the whole fleet (Zen3/Zen4/Zen5). Deliberately NOT `_NVREG`
# (=32 under AVX-512 here): this kernel is scalar and LLVM allocates it in xmm0-15, so the
# vector-register count is the wrong resource. Being W-independent is the point — Zen3 (AVX2, W=4) is
# the worst getrs@8 cell and no AVX-512-width trick could close it.
#   _TRSV_REG_MAX = _SCALAR_FPREGS = 16
# The bound is the register file itself, not a no-spill margin below it. Past about 12 the unrolled
# body does spill temps and its cost grows faster — but the fallback it replaces issues ONE CALL PER
# COLUMN and grows faster still, so the kernel keeps winning to the end of the file. Measured Zen4
# against `_trsv_simd!`, all eight uplo × trans × diag shapes, Chairmarks median, worst cell per n:
#   n      12     13     14     15     16
#   worst 2.18   2.39   2.42   2.32   2.21
# 40 cells, none below 2.2. Measure this with a LITERAL `Val(n)` in its own branch: a `Val(n)` built
# from a runtime variable is a dynamic dispatch, and reads as a flat ~270 ns for every n regardless of
# the kernel — an n-independent plateau is the tell that the harness is timing itself.
# PDM: Derived — architectural scalar FP register file: 16 (x86-64 xmm0-15) vs 32 (AArch64 v0-31). Same ISA fact as _NVREG, which was already derived; this one was hardcoded. | tune: n/a
# DERIVED 2026-08-21, repaying debt. This was `= 16` with the comment "x86-64 xmm0-15; architectural"
# sitting beside it — the derivation was written in prose and not in code, which is the exact shape
# req#8 exists to forbid. BEHAVIOUR-NEUTRAL ON THIS FLEET by construction: all three boxes are x86-64,
# so it reads 16 on every box here. What it buys is the ARM case, where 32 architectural FP registers
# are available and a hardcoded 16 would silently halve the trsv register budget on an M-series part.
# ⚠ That extrapolation is UNMEASURED: on AArch64 the bound reads 32, which generates unrolled bodies
# up to n=32 (O(n²) statements each, eight shapes) and has never been timed or compile-cost-checked
# on that hardware. Validate there before trusting it.
const _SCALAR_FPREGS = Sys.ARCH === :x86_64 ? 16 : 32
# PDM: Derived — formula over detected consts: `_SCALAR_FPREGS`
const _TRSV_REG_MAX = @load_preference("trsv_reg_max", _SCALAR_FPREGS)::Int

# Runtime n → `Val(n)` ladder, emitted from `_TRSV_REG_MAX` so the generated set tracks the bound and
# no size is hand-listed. `_trsv_simd!` solves what the unrolled set does not: a size above it, and a
# diagonal the register kernel rejects. The operands arrive as raw pointers and a stride (see
# `_trsv_reg_n!`) and are wrapped here, inside the inlined kernel. True when x holds the solution;
# with `fallback` false a rejected diagonal returns false and leaves x as it was.
@generated function _trsv_reg_val!(::Val{UP}, ::Val{TR}, ::Val{UNIT}, n::Int, Ap::Ptr{T}, lda::Int, xp::Ptr{T}, fallback::Bool) where {UP, TR, UNIT, T}
    body = false
    for N in _TRSV_REG_MAX:-1:1
        body = Expr(
            :if, :(n == $N),
            :(_trsv_reg!(Val($N), Val($UP), Val($TR), Val($UNIT), PtrMatrix{$T}(Ap, $N, $N, lda), PtrVector{$T}(xp, $N))), body
        )
    end
    return quote
        $(Expr(:meta, :inline))
        ($body) && return true
        fallback || return false
        @noinline _trsv_simd!($UP, $TR, $UNIT, n, PtrMatrix{$T}(Ap, n, n, lda), PtrVector{$T}(xp, n))
        return true
    end
end

# `up`/`tr`/`unit` reach the generated kernel as type parameters, so each is peeled by an explicit
# branch: `Val(up)` on a runtime `Bool` would be a dynamic dispatch.
# The operands are a raw pointer, a stride and a pointer, not arrays: the unrolled kernel set (8 shapes ×
# `_TRSV_REG_MAX` sizes) is the largest body in the library, so it is compiled once per element type
# rather than once per container type. Scalars, because a `PtrMatrix` argument is passed through memory
# and measured 1-5 ns slower per call at n=4-16. The caller keeps A and x rooted. Each shape is its own
# non-inlined body (`_trsv_reg_unit!`): one body holding all eight shapes measured 4-6 ns slower per
# call at n=4-16 with the same instructions on the taken path.
@inline function _trsv_reg_n!(up::Bool, tr::Bool, unit::Bool, n::Int, Ap::Ptr{T}, lda::Int, xp::Ptr{T}, fallback::Bool = true) where {T}
    return if up
        tr ? _trsv_reg_unit!(Val(true), Val(true), unit, n, Ap, lda, xp, fallback) :
            _trsv_reg_unit!(Val(true), Val(false), unit, n, Ap, lda, xp, fallback)
    else
        tr ? _trsv_reg_unit!(Val(false), Val(true), unit, n, Ap, lda, xp, fallback) :
            _trsv_reg_unit!(Val(false), Val(false), unit, n, Ap, lda, xp, fallback)
    end
end

@inline function _trsv_reg_unit!(::Val{UP}, ::Val{TR}, unit::Bool, n::Int, Ap, lda::Int, xp, fallback::Bool) where {UP, TR}
    return unit ? (@noinline _trsv_reg_val!(Val(UP), Val(TR), Val(true), n, Ap, lda, xp, fallback)) :
        (@noinline _trsv_reg_val!(Val(UP), Val(TR), Val(false), n, Ap, lda, xp, fallback))
end

# ── FUSED F=8 PANEL SWEEP FOR THE **T** FORMS ────────────────────────────────────────────────────
# The N forms have had `_trsv_fused8!` for a while; the T forms never got the equivalent, and that
# asymmetry IS the potrsL miss. `potrs` issues L/N then L/T over the SAME n²/2 triangle, so the two
# passes move identical bytes — yet measured per-pass (bench/probes/potrs_pass_decomp.jl, one process,
# production entries, floor-subtracted):
#
#     n           128    256    512   1024   2048
#     Zen4 T/N    2.25   1.97   1.40   1.27   1.10      L,N 39.6 GB/s vs L,T 17.6 GB/s at n=128
#     Zen5 T/N    2.06   1.65   1.56   1.27   1.11      L,N 28.3 GB/s vs L,T 13.7 GB/s at n=128
#
# and the ONE size where T/N approaches 1 (2048) is the ONE size where potrsL gates. Structure was
# measured at ~0% and po2-`lda` padding at ~0-4%, so neither is the cause; and forcing the T form onto
# the existing BLOCKED path buys only 1.00-1.05 (measured both boxes) — confirming `_TRI_T_UNB`'s own
# recorded "1-6%" and proving blocking is not the answer.
#
# WHY THE T FORM WAS SLOWER. Back/forward substitution by dots (`_trsv_simd!`) issues ONE reduction per
# column: n dependent `_dot_simd` calls, each with its own horizontal reduce on the critical path, and
# x reloaded from memory every column. This kernel amortises that over a panel of F=8: the rows already
# solved (the "tall" region) contribute to all 8 columns at once through 8 INDEPENDENT accumulators —
# one pass over the panel's 8 columns, one horizontal reduce per column per panel instead of per
# column per row-block — and only the 8×8 triangle stays serial. That is the same trade
# `_trsv_fused8!` makes for the N form, transposed: 8 fused dots instead of 8 fused axpys.
# Panel width. F=8 matches `_trsv_fused8!` and the number of independent accumulators the kernel keeps
# live; the routing bound below is expressed as a multiple of it rather than as a bare size literal.
# PDM: Literal — trsv-T fuse factor; the routing bound is expressed as a multiple of it. TUNABLE.
const _TRSV_T_F = 8

# Which solve the L,T panels use for their 8×8 diagonal block: the register-resident `_trsv_reg!`
# (x held in registers, reciprocals taken up front, ~9 cycles of dependent latency per column) or the
# in-memory loop (a divide and a store-to-load hop per column, and each column's sum taking the newest
# value first, ~30 cycles per column). The block's chain is serial with the panel sweep, so it is
# most of the call at small n and a shrinking share as the sweep grows.
#
# Bound: the triangle must be L3-resident. Measured on Zen4 (register / in-memory, median of 8
# rounds): n=64 1.99, 128 1.84, 256 1.36, 512 1.20, 1000 1.09, 2104 1.01 — and BELOW 1 once the
# triangle is several times L3: n=4000 0.977, 4104 0.983. Why the faster block loses there is not
# established, so the bound is the residency edge on the safe side of the measured loss and
# nothing finer.
# PDM: Derived — L3 residency of the n(n+1)/2 triangle; `_L3_BYTES` is detected.
@inline _trsvt_regtri(::Type{T}, n::Int) where {T} = (n * (n + 1) ÷ 2) * sizeof(T) <= _L3_BYTES

# `REG` selects the diagonal-block solve and is a type parameter, not a runtime flag, so each form is
# its own specialization and neither carries the other's code. Both forms compiled into one body
# measured the in-memory path 4-19% slower on Zen5 at n=2048-4096 (trsv L,T and potrs). `_trsv!`
# calls each form out of line, so neither is compiled into one body beside the other.
@inline function _trsv_fused8_t!(up::Bool, unit::Bool, n::Int, A, x, ::Val{REG}) where {REG}
    T = eltype(A); W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    GC.@preserve A x begin
        Ap = pointer(A); xp = _ptr(x); lda = stride(A, 2)
        if up                                     # U,T ⇒ Uᵀ lower ⇒ FORWARD, panels ascending
            lo = 1
            @inbounds while lo <= n
                hi = min(n, lo + 7)
                top = lo - 1                      # rows already solved: 1..lo-1, contiguous from row 1
                if top > 0
                    if hi - lo + 1 == 8
                        c0 = Ap + (lo - 1) * lda * sz; c1 = c0 + lda * sz; c2 = c1 + lda * sz
                        c3 = c2 + lda * sz; c4 = c3 + lda * sz; c5 = c4 + lda * sz
                        c6 = c5 + lda * sz; c7 = c6 + lda * sz
                        a0 = zero(V); a1 = zero(V); a2 = zero(V); a3 = zero(V)
                        a4 = zero(V); a5 = zero(V); a6 = zero(V); a7 = zero(V)
                        i = 0
                        @_line_aligned while i + W <= top
                            o = i * sz; xv = vload(V, xp + o)
                            a0 = muladd(vload(V, c0 + o), xv, a0); a1 = muladd(vload(V, c1 + o), xv, a1)
                            a2 = muladd(vload(V, c2 + o), xv, a2); a3 = muladd(vload(V, c3 + o), xv, a3)
                            a4 = muladd(vload(V, c4 + o), xv, a4); a5 = muladd(vload(V, c5 + o), xv, a5)
                            a6 = muladd(vload(V, c6 + o), xv, a6); a7 = muladd(vload(V, c7 + o), xv, a7)
                            i += W
                        end
                        s0 = sum(a0); s1 = sum(a1); s2 = sum(a2); s3 = sum(a3)
                        s4 = sum(a4); s5 = sum(a5); s6 = sum(a6); s7 = sum(a7)
                        while i < top             # scalar tail of the tall region
                            xi = unsafe_load(xp, i + 1)
                            s0 += unsafe_load(c0, i + 1) * xi; s1 += unsafe_load(c1, i + 1) * xi
                            s2 += unsafe_load(c2, i + 1) * xi; s3 += unsafe_load(c3, i + 1) * xi
                            s4 += unsafe_load(c4, i + 1) * xi; s5 += unsafe_load(c5, i + 1) * xi
                            s6 += unsafe_load(c6, i + 1) * xi; s7 += unsafe_load(c7, i + 1) * xi
                            i += 1
                        end
                        unsafe_store!(xp, unsafe_load(xp, lo) - s0, lo)
                        unsafe_store!(xp, unsafe_load(xp, lo + 1) - s1, lo + 1)
                        unsafe_store!(xp, unsafe_load(xp, lo + 2) - s2, lo + 2)
                        unsafe_store!(xp, unsafe_load(xp, lo + 3) - s3, lo + 3)
                        unsafe_store!(xp, unsafe_load(xp, lo + 4) - s4, lo + 4)
                        unsafe_store!(xp, unsafe_load(xp, lo + 5) - s5, lo + 5)
                        unsafe_store!(xp, unsafe_load(xp, lo + 6) - s6, lo + 6)
                        unsafe_store!(xp, unsafe_load(xp, lo + 7) - s7, lo + 7)
                    else                          # ragged final panel
                        for k in lo:hi
                            s = _dot_simd(top, Ap + (k - 1) * lda * sz, xp, T)
                            unsafe_store!(xp, unsafe_load(xp, k) - s, k)
                        end
                    end
                end
                solved = false
                if REG && hi - lo + 1 == 8
                    dblk = PtrMatrix{T}(Ap + ((lo - 1) * lda + lo - 1) * sz, 8, 8, lda)
                    xo = xp + (lo - 1) * sz
                    solved = unit ? _trsv_reg!(Val(8), Val(true), Val(true), Val(true), dblk, xo) :
                        _trsv_reg!(Val(8), Val(true), Val(true), Val(false), dblk, xo)
                end
                if !solved                        # also a full panel whose diagonal `_trsv_reg!` rejects
                    for j in lo:hi                # F×F triangle: chain is F, not n
                        cp = Ap + (j - 1) * lda * sz
                        s = unsafe_load(xp, j)
                        for i in lo:(j - 1)
                            s -= unsafe_load(cp, i) * unsafe_load(xp, i)
                        end
                        unsafe_store!(xp, unit ? s : s / unsafe_load(cp + (j - 1) * sz), j)
                    end
                end
                lo = hi + 1
            end
        else                                      # L,T ⇒ Lᵀ upper ⇒ BACKWARD, panels descending
            hi = n
            @inbounds while hi > 0
                lo = max(1, hi - 7)
                rest = n - hi                     # rows already solved: hi+1..n, contiguous below hi
                if rest > 0
                    if hi - lo + 1 == 8
                        c0 = Ap + ((lo - 1) * lda + hi) * sz; c1 = c0 + lda * sz; c2 = c1 + lda * sz
                        c3 = c2 + lda * sz; c4 = c3 + lda * sz; c5 = c4 + lda * sz
                        c6 = c5 + lda * sz; c7 = c6 + lda * sz
                        xb = xp + hi * sz
                        a0 = zero(V); a1 = zero(V); a2 = zero(V); a3 = zero(V)
                        a4 = zero(V); a5 = zero(V); a6 = zero(V); a7 = zero(V)
                        i = 0
                        @_line_aligned while i + W <= rest
                            o = i * sz; xv = vload(V, xb + o)
                            a0 = muladd(vload(V, c0 + o), xv, a0); a1 = muladd(vload(V, c1 + o), xv, a1)
                            a2 = muladd(vload(V, c2 + o), xv, a2); a3 = muladd(vload(V, c3 + o), xv, a3)
                            a4 = muladd(vload(V, c4 + o), xv, a4); a5 = muladd(vload(V, c5 + o), xv, a5)
                            a6 = muladd(vload(V, c6 + o), xv, a6); a7 = muladd(vload(V, c7 + o), xv, a7)
                            i += W
                        end
                        s0 = sum(a0); s1 = sum(a1); s2 = sum(a2); s3 = sum(a3)
                        s4 = sum(a4); s5 = sum(a5); s6 = sum(a6); s7 = sum(a7)
                        while i < rest
                            xi = unsafe_load(xb, i + 1)
                            s0 += unsafe_load(c0, i + 1) * xi; s1 += unsafe_load(c1, i + 1) * xi
                            s2 += unsafe_load(c2, i + 1) * xi; s3 += unsafe_load(c3, i + 1) * xi
                            s4 += unsafe_load(c4, i + 1) * xi; s5 += unsafe_load(c5, i + 1) * xi
                            s6 += unsafe_load(c6, i + 1) * xi; s7 += unsafe_load(c7, i + 1) * xi
                            i += 1
                        end
                        unsafe_store!(xp, unsafe_load(xp, lo) - s0, lo)
                        unsafe_store!(xp, unsafe_load(xp, lo + 1) - s1, lo + 1)
                        unsafe_store!(xp, unsafe_load(xp, lo + 2) - s2, lo + 2)
                        unsafe_store!(xp, unsafe_load(xp, lo + 3) - s3, lo + 3)
                        unsafe_store!(xp, unsafe_load(xp, lo + 4) - s4, lo + 4)
                        unsafe_store!(xp, unsafe_load(xp, lo + 5) - s5, lo + 5)
                        unsafe_store!(xp, unsafe_load(xp, lo + 6) - s6, lo + 6)
                        unsafe_store!(xp, unsafe_load(xp, lo + 7) - s7, lo + 7)
                    else
                        for k in lo:hi
                            s = _dot_simd(rest, Ap + ((k - 1) * lda + hi) * sz, xp + hi * sz, T)
                            unsafe_store!(xp, unsafe_load(xp, k) - s, k)
                        end
                    end
                end
                solved = false
                if REG && hi - lo + 1 == 8
                    dblk = PtrMatrix{T}(Ap + ((lo - 1) * lda + lo - 1) * sz, 8, 8, lda)
                    xo = xp + (lo - 1) * sz
                    solved = unit ? _trsv_reg!(Val(8), Val(false), Val(true), Val(true), dblk, xo) :
                        _trsv_reg!(Val(8), Val(false), Val(true), Val(false), dblk, xo)
                end
                if !solved                        # also a full panel whose diagonal `_trsv_reg!` rejects
                    for j in hi:-1:lo             # F×F triangle, backward
                        cp = Ap + (j - 1) * lda * sz
                        s = unsafe_load(xp, j)
                        for i in (j + 1):hi
                            s -= unsafe_load(cp, i) * unsafe_load(xp, i)
                        end
                        unsafe_store!(xp, unit ? s : s / unsafe_load(cp + (j - 1) * sz), j)
                    end
                end
                hi = lo - 1
            end
        end
    end
    return x
end

# `UP` is a type parameter so each triangle compiles as its own body: compiled standalone with a runtime
# `up`, both sweeps shared one body and the register allocator spilled a loop bound inside an 8-FMA panel
# loop.
# The 8×8 diagonal block of an N-form panel, solved by `_trsv_reg!` on the block at `dp` (leading
# dimension `lda`) and the 8 entries of x at `xo`. Its chain is serial with the panel sweep, which
# is why it is held in registers rather than walked through memory. False when the block is left
# unsolved (`_trsv_reg!`). `rp` is `nothing` or points to the block's 8 screened reciprocals.
@inline function _trsv_reg_tri8!(::Val{UP}, unit::Bool, dp::Ptr{T}, lda::Int, xo::Ptr{T}, rp) where {UP, T}
    blk = PtrMatrix{T}(dp, 8, 8, lda)
    return unit ? _trsv_reg!(Val(8), Val(UP), Val(false), Val(true), blk, xo) :
        _trsv_reg!(Val(8), Val(UP), Val(false), Val(false), blk, xo, rp)
end

# `rcp` is `nothing`, or the reciprocals of the whole diagonal after `_trsv_rcp_fill!` returned true:
# the full panels then read them. A ragged panel divides either way, so both forms return the same bits.
@inline function _trsv_fused8!(::Val{UP}, unit::Bool, n::Int, A, x, rcp = nothing) where {UP}
    up = UP
    T = eltype(A); W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    GC.@preserve A x begin
        Ap = pointer(A); xp = _ptr(x); lda = stride(A, 2)
        if up                                     # U,N: panels backward from column n
            hi = n
            @inbounds while hi > 0
                lo = max(1, hi - 7)
                # Full panel: x held in registers (see `_trsvt_regtri`). The dividing loop solves a
                # ragged panel, and a full one whose diagonal the register solve rejects.
                if !(hi - lo + 1 == 8 && _trsv_reg_tri8!(Val(true), unit, Ap + ((lo - 1) * lda + lo - 1) * sz, lda, xp + (lo - 1) * sz, _rcp_at(rcp, lo)))
                    for j in hi:-1:lo             # F×F triangle: chain is F, not n
                        cp = Ap + (j - 1) * lda * sz
                        xj = unit ? unsafe_load(xp, j) :
                            unsafe_load(xp, j) / unsafe_load(cp + (j - 1) * sz)
                        unsafe_store!(xp, xj, j)
                        for i in lo:(j - 1)
                            unsafe_store!(xp, unsafe_load(xp, i) - xj * unsafe_load(cp, i), i)
                        end
                    end
                end
                top = lo - 1
                if top > 0
                    if hi - lo + 1 == 8           # full panel: fused, broadcasts hoisted
                        c0 = Ap + (lo - 1) * lda * sz; c1 = c0 + lda * sz; c2 = c1 + lda * sz
                        c3 = c2 + lda * sz; c4 = c3 + lda * sz; c5 = c4 + lda * sz
                        c6 = c5 + lda * sz; c7 = c6 + lda * sz
                        b0 = V(-unsafe_load(xp, lo));     b1 = V(-unsafe_load(xp, lo + 1))
                        b2 = V(-unsafe_load(xp, lo + 2)); b3 = V(-unsafe_load(xp, lo + 3))
                        b4 = V(-unsafe_load(xp, lo + 4)); b5 = V(-unsafe_load(xp, lo + 5))
                        b6 = V(-unsafe_load(xp, lo + 6)); b7 = V(-unsafe_load(xp, lo + 7))
                        # Same last-W-rows vector as the L,N sweep below.
                        ov = top > W && !iszero(top % W)
                        tv = zero(V)
                        if ov
                            o = (top - W) * sz; tv = vload(V, xp + o)
                            tv = muladd(b0, vload(V, c0 + o), tv); tv = muladd(b1, vload(V, c1 + o), tv)
                            tv = muladd(b2, vload(V, c2 + o), tv); tv = muladd(b3, vload(V, c3 + o), tv)
                            tv = muladd(b4, vload(V, c4 + o), tv); tv = muladd(b5, vload(V, c5 + o), tv)
                            tv = muladd(b6, vload(V, c6 + o), tv); tv = muladd(b7, vload(V, c7 + o), tv)
                        end
                        i = 0
                        @_line_aligned while i + W <= top
                            o = i * sz; acc = vload(V, xp + o)
                            acc = muladd(b0, vload(V, c0 + o), acc); acc = muladd(b1, vload(V, c1 + o), acc)
                            acc = muladd(b2, vload(V, c2 + o), acc); acc = muladd(b3, vload(V, c3 + o), acc)
                            acc = muladd(b4, vload(V, c4 + o), acc); acc = muladd(b5, vload(V, c5 + o), acc)
                            acc = muladd(b6, vload(V, c6 + o), acc); acc = muladd(b7, vload(V, c7 + o), acc)
                            vstore(acc, xp + o); i += W
                        end
                        ov && (vstore(tv, xp + (top - W) * sz); i = top)
                        @inbounds while i < top
                            s = unsafe_load(xp, i + 1)
                            for k in lo:hi
                                s -= unsafe_load(Ap + ((k - 1) * lda + i) * sz) * unsafe_load(xp, k)
                            end
                            unsafe_store!(xp, s, i + 1); i += 1
                        end
                    else                          # ragged final panel
                        @inbounds for k in lo:hi
                            _axpy_simd!(top, -unsafe_load(xp, k), Ap + (k - 1) * lda * sz, xp)
                        end
                    end
                end
                hi = lo - 1
            end
        else                                      # L,N: panels forward from column 1
            lo = 1
            @inbounds while lo <= n
                hi = min(n, lo + 7)
                if !(hi - lo + 1 == 8 && _trsv_reg_tri8!(Val(false), unit, Ap + ((lo - 1) * lda + lo - 1) * sz, lda, xp + (lo - 1) * sz, _rcp_at(rcp, lo)))
                    for j in lo:hi
                        cp = Ap + (j - 1) * lda * sz
                        xj = unit ? unsafe_load(xp, j) :
                            unsafe_load(xp, j) / unsafe_load(cp + (j - 1) * sz)
                        unsafe_store!(xp, xj, j)
                        for i in (j + 1):hi
                            unsafe_store!(xp, unsafe_load(xp, i) - xj * unsafe_load(cp, i), i)
                        end
                    end
                end
                rest = n - hi
                if rest > 0
                    if hi - lo + 1 == 8
                        c0 = Ap + ((lo - 1) * lda + hi) * sz; c1 = c0 + lda * sz; c2 = c1 + lda * sz
                        c3 = c2 + lda * sz; c4 = c3 + lda * sz; c5 = c4 + lda * sz
                        c6 = c5 + lda * sz; c7 = c6 + lda * sz
                        b0 = V(-unsafe_load(xp, lo));     b1 = V(-unsafe_load(xp, lo + 1))
                        b2 = V(-unsafe_load(xp, lo + 2)); b3 = V(-unsafe_load(xp, lo + 3))
                        b4 = V(-unsafe_load(xp, lo + 4)); b5 = V(-unsafe_load(xp, lo + 5))
                        b6 = V(-unsafe_load(xp, lo + 6)); b7 = V(-unsafe_load(xp, lo + 7))
                        yp = xp + hi * sz
                        # Rows past the last full vector: one vector over the LAST W rows, read before the
                        # loop overwrites the rows it shares with the loop's final vector and stored after.
                        # Both compute those rows from the same inputs in the same order, so the overlap is
                        # written twice with one value. Rows under W fall to the scalar loop below.
                        ov = rest > W && !iszero(rest % W)
                        tv = zero(V)
                        if ov
                            o = (rest - W) * sz; tv = vload(V, yp + o)
                            tv = muladd(b0, vload(V, c0 + o), tv); tv = muladd(b1, vload(V, c1 + o), tv)
                            tv = muladd(b2, vload(V, c2 + o), tv); tv = muladd(b3, vload(V, c3 + o), tv)
                            tv = muladd(b4, vload(V, c4 + o), tv); tv = muladd(b5, vload(V, c5 + o), tv)
                            tv = muladd(b6, vload(V, c6 + o), tv); tv = muladd(b7, vload(V, c7 + o), tv)
                        end
                        i = 0
                        @_line_aligned while i + W <= rest
                            o = i * sz; acc = vload(V, yp + o)
                            acc = muladd(b0, vload(V, c0 + o), acc); acc = muladd(b1, vload(V, c1 + o), acc)
                            acc = muladd(b2, vload(V, c2 + o), acc); acc = muladd(b3, vload(V, c3 + o), acc)
                            acc = muladd(b4, vload(V, c4 + o), acc); acc = muladd(b5, vload(V, c5 + o), acc)
                            acc = muladd(b6, vload(V, c6 + o), acc); acc = muladd(b7, vload(V, c7 + o), acc)
                            vstore(acc, yp + o); i += W
                        end
                        ov && (vstore(tv, yp + (rest - W) * sz); i = rest)
                        @inbounds while i < rest
                            s = unsafe_load(yp, i + 1)
                            for k in lo:hi
                                s -= unsafe_load(Ap + ((k - 1) * lda + hi + i) * sz) * unsafe_load(xp, k)
                            end
                            unsafe_store!(yp, s, i + 1); i += 1
                        end
                    else
                        @inbounds for k in lo:hi
                            _axpy_simd!(
                                rest, -unsafe_load(xp, k),
                                Ap + ((k - 1) * lda + hi) * sz, xp + hi * sz
                            )
                        end
                    end
                end
                lo = hi + 1
            end
        end
    end
    return x
end

@inline function _trsv_blk!(up::Bool, tr::Bool, unit::Bool, n::Int, A, x)
    NB = _TRI_NB
    # TINY/SMALL N FORMS. `_trsv_simd!` is dominated by its PER-COLUMN loop, not by arithmetic: a 3-term
    # fit of its measured curve (t = c + a·n + b·n², Zen4, floor-subtracted, reps=32) gives c=2.11 ns,
    # a=9.33 ns/COLUMN (~26 cycles at the locked 2.81 GHz), b=0.0675 ns/n² — at n=8 that is 2.6% fixed / 92.1% per-column /
    # 5.3% arithmetic, and still 81% per-column at n=32. The cause is the `_axpy_simd!` call per column
    # with lengths n-1..0, every one below the vector width, so each pays a call and a regime ladder to
    # move at most W-1 scalars. Two replacements, measured (worst shape of the four, vs `_trsv_simd!`):
    #   n ≤ _TRSV_REG_MAX → `_trsv_reg!`, and it wins on ALL EIGHT (uplo × trans × diag) shapes.
    # The T forms route here too, and they are the same code: transposing flips which triangle is
    # swept and swaps the off-diagonal load's indices, nothing else. Measured against `_trsv_simd!`
    # (Zen4, n=8/11/12, median of Chairmarks samples): worst cell 1.26 at U/T/unit n=8, best 5.01,
    # and every one of the 24 cells is above 1.
    # `_trsv!` routes those sizes to `_trsv_reg_n!`, and the fused L,T and N panel sweeps to their
    # kernels, before calling this body; neither reaches here. A routing change at these sizes must be
    # timed per shape: getrs issues one L,unit and one U,non-unit solve, so an end-to-end average
    # can hide a loss on one of them.
    # trsv-T (forward/back substitution by dots): unblocked wins only at small n (n≤_TRI_T_UNB); above
    # that, blocking offloads the O(n²) off-diagonal to gemv-T and wins (fleet-measured). See _TRI_T_UNB.
    (n <= NB || (tr && n <= _fh_tri_t_unb())) && return _trsv_simd!(up, tr, unit, n, A, x)
    # N forms use column-block J so the off-diagonal scatter is a TALL gemv-N (good A locality).
    @inbounds if !tr && up               # U,N back: J descending; solve diag then tall scatter UP
        ib = (cld(n, NB) - 1) * NB
        while ib >= 0
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb)
            _trsv_simd!(true, false, unit, nb, view(A, J, J), view(x, J))
            ib > 0 && _tri_scat!(view(x, 1:ib), view(A, 1:ib, J), view(x, J), -one(eltype(A)))
            ib -= NB
        end
    elseif !tr && !up                    # L,N fwd: J ascending; solve diag then tall scatter DOWN
        ib = 0
        while ib < n
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb); je = ib + nb
            _trsv_simd!(false, false, unit, nb, view(A, J, J), view(x, J))
            je < n && _tri_scat!(view(x, (je + 1):n), view(A, (je + 1):n, J), view(x, J), -one(eltype(A)))
            ib += NB
        end
    elseif tr && up                      # U,T forward: I ascending; gemv-T(−, rows above) then solve(ᵀ)
        ib = 0
        while ib < n
            nb = min(NB, n - ib); I = (ib + 1):(ib + nb)
            ib > 0 && _tri_scatT!(view(x, I), view(A, 1:ib, I), view(x, 1:ib), -one(eltype(A)))
            _trsv_simd!(true, true, unit, nb, view(A, I, I), view(x, I))
            ib += NB
        end
    else                                 # L,T back: I descending; gemv-T(−, rows below) then solve(ᵀ)
        ib = (cld(n, NB) - 1) * NB
        while ib >= 0
            nb = min(NB, n - ib); I = (ib + 1):(ib + nb)
            ib + nb < n && _tri_scatT!(view(x, I), view(A, (ib + nb + 1):n, I), view(x, (ib + nb + 1):n), -one(eltype(A)))
            _trsv_simd!(false, true, unit, nb, view(A, I, I), view(x, I))
            ib -= NB
        end
    end
    return x
end

# x := op(A)·x, A triangular. trans: false=N, true=T/C; cj: conjugate; unit: unit diagonal.
# Complex unit-stride single-vector-op eligibility (trmv/trsv).
@inline function _l2vc_ok(A, x, incx::Integer)
    T = eltype(A)
    return incx == 1 && T <: BlasComplex && eltype(x) === T &&
        _strided1(A) && _dense1(x)
end
# Dual-pair twin (docs/src/dual_l2.md §2.4-2.5): the same drivers, generic over the pair type.
@inline function _l2vp_ok(A, x, incx::Integer)
    T = eltype(A)
    return incx == 1 && _pairT(T) && eltype(x) === T &&
        _strided1(A) && _dense1(x)
end

# Barrier: resolve the runtime conj flag to a compile-time Val so _dot_cmplx_simd (@generated on Val{CJ})
# doesn't dynamic-dispatch. Both branches return Complex{T} → type-stable.
@inline _dot_cmplx_disp(L::Int, ap, xp, ::Type{T}, cj::Bool) where {T <: BlasReal} =
    cj ? _dot_cmplx_simd(L, ap, xp, T, Val(true)) : _dot_cmplx_simd(L, ap, xp, T, Val(false))
# The pair-type dispatch the triangular drivers use: complex as above; dual wraps the bare (value, partial)
# and ignores `cj` (conj is the identity on a Real).
@inline _pair_dot_disp(::Type{Complex{T}}, L::Int, ap, xp, cj::Bool) where {T <: BlasReal} = _dot_cmplx_disp(L, ap, xp, T, cj)
@inline _pair_dot_disp(::Type{P}, L::Int, ap, xp, cj::Bool) where {P} =
    _mkpair(P, _dot_pair_simd(Val(:dual), L, ap, xp, _pairvT(P), Val(false))...)

# Complex trmv (x := op(A)·x, A triangular, in place). N forms are per-column complex axpys into x; T/C
# forms are per-column complex dots — reusing the gating L1 kernels (like ger/gemv-T). Diagonal scalar.
function _trmv_cmplx!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Int, A, x) where {}
    P = eltype(A); csz = sizeof(P)                          # pair type: Complex{T} or Dual{Tag,T,1} (dual_l2.md §2.4)
    GC.@preserve A x begin
        Ap = Ptr{P}(pointer(A)); xp = Ptr{P}(_ptr(x)); ldc = stride(A, 2)
        djj(j) = (a = unsafe_load(Ap, (j - 1) * ldc + j); cj ? conj(a) : a)
        colp(r, j) = Ap + ((j - 1) * ldc + (r - 1)) * csz
        if !tr                                               # x := A·x, column axpy
            if up
                @inbounds for j in 1:n
                    xj = unsafe_load(xp, j)
                    j > 1 && _axpy_pair_simd!(_palg(P), j - 1, _parts(xj)..., colp(1, j), xp)
                    unit || unsafe_store!(xp, xj * unsafe_load(Ap, (j - 1) * ldc + j), j)
                end
            else
                @inbounds for j in n:-1:1
                    xj = unsafe_load(xp, j)
                    j < n && _axpy_pair_simd!(_palg(P), n - j, _parts(xj)..., colp(j + 1, j), xp + j * csz)
                    unit || unsafe_store!(xp, xj * unsafe_load(Ap, (j - 1) * ldc + j), j)
                end
            end
        else                                                 # x := op(A)ᵀ·x, column dot
            if up
                @inbounds for j in n:-1:1
                    s = unit ? unsafe_load(xp, j) : unsafe_load(xp, j) * djj(j)
                    j > 1 && (s += _pair_dot_disp(P, j - 1, colp(1, j), xp, cj))
                    unsafe_store!(xp, s, j)
                end
            else
                @inbounds for j in 1:n
                    s = unit ? unsafe_load(xp, j) : unsafe_load(xp, j) * djj(j)
                    j < n && (s += _pair_dot_disp(P, n - j, colp(j + 1, j), xp + j * csz, cj))
                    unsafe_store!(xp, s, j)
                end
            end
        end
    end
    return x
end

# Reciprocal-of-diagonal scratch for complex trsv (per real type; single-thread — no MT here). The
# in-loop complex DIVIDE sits on the sequential substitution CRITICAL PATH (each x[j] feeds the next
# column's axpy/dot) — Julia's Complex `/` (Smith's robust algorithm) latency is fully exposed and
# dominates small n (ztrsv n≤256 was 0.65–0.96 vs OB; ztrmv, SAME axpy but NO divide, gates). Precompute
# r[j]=1/diag up front (all independent → pipelined, throughput-bound) with `_crecip`, then MULTIPLY in
# the loop.
# The buffer holds 512 reciprocals. `_trsv_cmplx!` divides in the loop for a longer unblocked solve
# (where the vector width is 8 that is n in 513:1024) and for a diagonal with a reciprocal it cannot
# use (`_crecip_usable`, `_pair_rcp_ok`).
const _TRSV_RCP64 = Base.OncePerThread{Vector{ComplexF64}}(() -> Vector{ComplexF64}(undef, 512))
const _TRSV_RCP32 = Base.OncePerThread{Vector{ComplexF32}}(() -> Vector{ComplexF32}(undef, 512))
@inline _trsv_rcpbuf(::Type{Float64}) = _TRSV_RCP64()
@inline _trsv_rcpbuf(::Type{Float32}) = _TRSV_RCP32()
# 1/d as conj(d)/|d|². |d|² underflows or overflows long before 1/d does (ComplexF32: |d| < 1e-19 or
# > 1e19), and 0·Inf then gives NaN, so where |d|² or 1/|d|² is not a normal number this falls back to
# Julia's scaled `inv`. One compare pair per diagonal element; the multiply-only solve loop is unchanged.
@inline _crecip_fast(d::Complex) = (r = real(d); i = imag(d); s = inv(muladd(r, r, i * i)); Complex(r * s, -i * s))
@inline _crecip_inrange(d::Complex) = (r = real(d); i = imag(d); t = muladd(r, r, i * i); floatmin(t) <= t <= inv(floatmin(t)))
@inline _crecip(d::Complex) = _crecip_inrange(d) ? _crecip_fast(d) : inv(d)
# May the reciprocal `z` stand in for a division? It must be finite and not subnormal: 1/d overflows
# for a subnormal `d` and is short of bits for a huge one. False for `d == 0`.
@inline _crecip_usable(z::Complex{T}) where {T} =
    isfinite(real(z)) & isfinite(imag(z)) & ((abs(real(z)) >= floatmin(T)) | (abs(imag(z)) >= floatmin(T)))
# rcp[j] = 1/dj(j) for j in 1:n. The loop runs the fast form and only records whether any |d|² left the
# range; the rare out-of-range entries are redone after it. A per-element branch to `inv` in the loop
# measured 2.5x slower than this (ComplexF32, n=512: 1475 ns against 636).
# Returns whether every stored reciprocal is usable; an in-range |d|² always gives one.
@inline function _crecip_fill!(rcp, n::Int, dj::F) where {F}
    ok = true
    @inbounds for j in 1:n
        d = dj(j); rcp[j] = _crecip_fast(d); ok &= _crecip_inrange(d)
    end
    ok && return true
    ok = true
    @inbounds for j in 1:n
        d = dj(j)
        if !_crecip_inrange(d)
            z = inv(d); rcp[j] = z; ok &= _crecip_usable(z)
        end
    end
    return ok
end
# The DUAL diagonal reciprocal shares the complex buffer as raw pair storage (dual_l2.md §4.1): 1/(c + dε) =
# 1/c − (d/c²)ε is stored as the two reals (r, −d·r²) in a Complex slot and read back with `_mkpair` — no complex
# arithmetic ever touches it. `_rcp_mul` is `x * rcp` for complex (unchanged) and the pair product for dual.
@inline function _pair_rcp(::Type{P}, d) where {P}
    v, p = _parts(d); r = inv(v)
    return Complex(r, -p * r * r)
end
# May that stored pair stand in for a division? The value reciprocal must be a normal number, and the
# partial finite: `r * r` overflows where the quotient's own partial is still representable.
@inline _pair_rcp_ok(z::Complex) = _rcp_ok(real(z)) & isfinite(imag(z))
# rcp[j] = `_pair_rcp` of dj(j) for j in 1:n; true when every one passes `_pair_rcp_ok`.
@inline function _pair_rcp_fill!(::Type{P}, rcp, n::Int, dj::F) where {P, F}
    ok = true
    @inbounds for j in 1:n
        z = _pair_rcp(P, dj(j)); rcp[j] = z; ok &= _pair_rcp_ok(z)
    end
    return ok
end
@inline _rcp_mul(::Type{Complex{T}}, x, z) where {T} = x * z
@inline _rcp_mul(::Type{P}, x, z) where {P} = x * _mkpair(P, real(z), imag(z))

# Complex trsv (solve op(A)·x = x in place). N forms = column substitution (axpy of −xⱼ into the rest);
# T/C forms = dot-based row substitution. Diagonal reciprocals precomputed off the critical path.
function _trsv_cmplx!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Int, A, x) where {}
    P = eltype(A); T = _pairvT(P); csz = sizeof(P)          # pair type: Complex{T} or Dual{Tag,T,1} (dual_l2.md §4.1)
    userc = !unit && n <= 512                                # precompute reciprocals off the crit path (both algebras)
    GC.@preserve A x begin
        Ap = Ptr{P}(pointer(A)); xp = Ptr{P}(_ptr(x)); ldc = stride(A, 2)
        djj(j) = (a = unsafe_load(Ap, (j - 1) * ldc + j); cj ? conj(a) : a)
        colp(r, j) = Ap + ((j - 1) * ldc + (r - 1)) * csz
        rcp = _trsv_rcpbuf(T)
        # r[j] = 1/diag, pipelined. One decision per call (so per diagonal block of the blocked
        # solve): a fill that reports an unusable reciprocal leaves every column to the division.
        if userc && P <: Complex
            userc = tr ? _crecip_fill!(rcp, n, djj) : _crecip_fill!(rcp, n, j -> unsafe_load(Ap, (j - 1) * ldc + j))
        elseif userc
            userc = tr ? _pair_rcp_fill!(P, rcp, n, djj) :
                _pair_rcp_fill!(P, rcp, n, j -> unsafe_load(Ap, (j - 1) * ldc + j))
        end
        if !tr                                               # op = A: column-oriented substitution
            if up                                            # back-substitution (j descending)
                @inbounds for j in n:-1:1
                    unit || unsafe_store!(xp, userc ? _rcp_mul(P, unsafe_load(xp, j), rcp[j]) : unsafe_load(xp, j) / unsafe_load(Ap, (j - 1) * ldc + j), j)
                    xj = unsafe_load(xp, j)
                    j > 1 && _axpy_pair_simd!(_palg(P), j - 1, _parts(-xj)..., colp(1, j), xp)
                end
            else                                             # forward-substitution (j ascending)
                @inbounds for j in 1:n
                    unit || unsafe_store!(xp, userc ? _rcp_mul(P, unsafe_load(xp, j), rcp[j]) : unsafe_load(xp, j) / unsafe_load(Ap, (j - 1) * ldc + j), j)
                    xj = unsafe_load(xp, j)
                    j < n && _axpy_pair_simd!(_palg(P), n - j, _parts(-xj)..., colp(j + 1, j), xp + j * csz)
                end
            end
        else                                                 # op = Aᵀ: dot-based row substitution
            if up                                            # forward (j ascending)
                @inbounds for j in 1:n
                    s = unsafe_load(xp, j)
                    j > 1 && (s -= _pair_dot_disp(P, j - 1, colp(1, j), xp, cj))
                    unsafe_store!(xp, unit ? s : (userc ? _rcp_mul(P, s, rcp[j]) : s / djj(j)), j)
                end
            else                                             # backward (j descending)
                @inbounds for j in n:-1:1
                    s = unsafe_load(xp, j)
                    j < n && (s -= _pair_dot_disp(P, n - j, colp(j + 1, j), xp + j * csz, cj))
                    unsafe_store!(xp, unit ? s : (userc ? _rcp_mul(P, s, rcp[j]) : s / djj(j)), j)
                end
            end
        end
    end
    return x
end

# Complex off-diagonal scatters for blocked trmv/trsv: y += α·op(Av)·xv (β=1 accumulate), reusing the
# gating complex gemv kernels. N → gemv-N; T/C → gemv-T/C with cj resolved to a compile-time Val.
# The OB-structure ri gemv (α folded, fresh accs, prefetch, m-blocked) beats the row-tile scatter on
# BOTH ISAs for the tall off-diagonal shape (m≫k=NB, β=1) — measured 0.71–0.96× row-tile across m on
# AVX-512, and it's the same kernel zgemvN already rides. (Was AVX-512→row-tile; that predated the ri tune.)
# `_gemv_n_ri_ship!`, NOT `_gemv_n_ri_cmplx!`: trmv!/trsv! carry a @noalloc contract and the latter
# consults a OncePerProcess whose init allocates — an all-paths proof fails on it even though this
# operand (m×NB, tall-skinny) can never reach the large-square tier that knob selects for.
@inline _tri_scat_cmplx!(yv, Av, xv, α::T) where {T} =
    _gemv_n_ri_ship!(size(Av, 1), size(Av, 2), α, Av, xv, yv, one(T), Val(false))
@inline _tri_scatT_cmplx!(yv, Av, xv, α::T, cj::Bool) where {T} =
    cj ? _gemv_tc_cmplx!(size(Av, 1), size(Av, 2), α, Av, xv, one(T), yv, Val(true)) :
    _gemv_tc_cmplx!(size(Av, 1), size(Av, 2), α, Av, xv, one(T), yv, Val(false))

# Blocked complex trmv/trsv (mirror of the real _trmv_blk!/_trsv_blk!): per-column kernel re-streams x
# at large n and serializes across columns. Block it — NB×NB diagonal via the per-column complex kernel
# (cache-resident), off-diagonal via the gating complex gemv (reads A once, no re-stream, not serialized).
@inline function _trmv_cmplx_blk!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Int, A, x)
    NB = _TRI_NB
    n <= (tr ? _TRI_C_BLK_MIN : _TRI_C_BLK_MIN_N) && return _trmv_cmplx!(up, tr, cj, unit, n, A, x)
    T = eltype(A)
    @inbounds if !tr && up               # U,N: J ascending; tall scatter UP then diag
        ib = 0
        while ib < n
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb)
            ib > 0 && _tri_scat_cmplx!(view(x, 1:ib), view(A, 1:ib, J), view(x, J), one(T))
            _trmv_cmplx!(true, false, cj, unit, nb, view(A, J, J), view(x, J))
            ib += NB
        end
    elseif !tr && !up                    # L,N: J descending; tall scatter DOWN then diag
        ib = (cld(n, NB) - 1) * NB
        while ib >= 0
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb); je = ib + nb
            je < n && _tri_scat_cmplx!(view(x, (je + 1):n), view(A, (je + 1):n, J), view(x, J), one(T))
            _trmv_cmplx!(false, false, cj, unit, nb, view(A, J, J), view(x, J))
            ib -= NB
        end
    elseif tr && up                      # U,T/C: I descending; diag(op) then gemv-T/C (rows above)
        ib = (cld(n, NB) - 1) * NB
        while ib >= 0
            nb = min(NB, n - ib); I = (ib + 1):(ib + nb)
            _trmv_cmplx!(true, true, cj, unit, nb, view(A, I, I), view(x, I))
            ib > 0 && _tri_scatT_cmplx!(view(x, I), view(A, 1:ib, I), view(x, 1:ib), one(T), cj)
            ib -= NB
        end
    else                                 # L,T/C: I ascending; diag(op) then gemv-T/C (rows below)
        ib = 0
        while ib < n
            nb = min(NB, n - ib); I = (ib + 1):(ib + nb)
            _trmv_cmplx!(false, true, cj, unit, nb, view(A, I, I), view(x, I))
            ib + nb < n && _tri_scatT_cmplx!(view(x, I), view(A, (ib + nb + 1):n, I), view(x, (ib + nb + 1):n), one(T), cj)
            ib += NB
        end
    end
    return x
end

@inline function _trsv_cmplx_blk!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Int, A, x)
    NB = _TRI_NB
    n <= (tr ? max(_TRI_C_BLK_MIN, _fh_tri_c_t_unb()) : _TRI_C_BLK_MIN_N) && return _trsv_cmplx!(up, tr, cj, unit, n, A, x)
    T = eltype(A)
    @inbounds if !tr && up               # U,N back: J descending; solve diag then tall scatter UP (−)
        ib = (cld(n, NB) - 1) * NB
        while ib >= 0
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb)
            _trsv_cmplx!(true, false, cj, unit, nb, view(A, J, J), view(x, J))
            ib > 0 && _tri_scat_cmplx!(view(x, 1:ib), view(A, 1:ib, J), view(x, J), -one(T))
            ib -= NB
        end
    elseif !tr && !up                    # L,N fwd: J ascending; solve diag then tall scatter DOWN (−)
        ib = 0
        while ib < n
            nb = min(NB, n - ib); J = (ib + 1):(ib + nb); je = ib + nb
            _trsv_cmplx!(false, false, cj, unit, nb, view(A, J, J), view(x, J))
            je < n && _tri_scat_cmplx!(view(x, (je + 1):n), view(A, (je + 1):n, J), view(x, J), -one(T))
            ib += NB
        end
    elseif tr && up                      # U,T/C fwd: I ascending; gemv-T/C(−, above) then solve(op)
        ib = 0
        while ib < n
            nb = min(NB, n - ib); I = (ib + 1):(ib + nb)
            ib > 0 && _tri_scatT_cmplx!(view(x, I), view(A, 1:ib, I), view(x, 1:ib), -one(T), cj)
            _trsv_cmplx!(true, true, cj, unit, nb, view(A, I, I), view(x, I))
            ib += NB
        end
    else                                 # L,T/C back: I descending; gemv-T/C(−, below) then solve(op)
        ib = (cld(n, NB) - 1) * NB
        while ib >= 0
            nb = min(NB, n - ib); I = (ib + 1):(ib + nb)
            ib + nb < n && _tri_scatT_cmplx!(view(x, I), view(A, (ib + nb + 1):n, I), view(x, (ib + nb + 1):n), -one(T), cj)
            _trsv_cmplx!(false, true, cj, unit, nb, view(A, I, I), view(x, I))
            ib -= NB
        end
    end
    return x
end

function _trmv!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Integer, A, x, incx::Integer)
    if _l2v_simd_ok(A, x, incx)
        return _trmv_blk!(up, tr, unit, Int(n), A, x)
    end
    _l2vc_ok(A, x, incx) && return _trmv_cmplx_blk!(up, tr, cj, unit, Int(n), A, x)
    _l2vp_ok(A, x, incx) && return _trmv_cmplx_blk!(up, tr, false, unit, Int(n), A, x)   # dual: 'C' == 'T'
    n = Int(n); sx = _start(n, incx)
    el = (i, j) -> cj ? conj(A[i, j]) : A[i, j]
    if !tr                                       # x := A·x
        if up
            @inbounds for j in 1:n
                xj = _ld(x, sx + (j - 1) * incx)
                for i in 1:(j - 1)
                    _st!(x, sx + (i - 1) * incx, _ld(x, sx + (i - 1) * incx) + xj * A[i, j])
                end
                unit || _st!(x, sx + (j - 1) * incx, xj * A[j, j])
            end
        else
            @inbounds for j in n:-1:1
                xj = _ld(x, sx + (j - 1) * incx)
                for i in n:-1:(j + 1)
                    _st!(x, sx + (i - 1) * incx, _ld(x, sx + (i - 1) * incx) + xj * A[i, j])
                end
                unit || _st!(x, sx + (j - 1) * incx, xj * A[j, j])
            end
        end
    else                                         # x := op(A)ᵀ·x
        if up
            @inbounds for j in n:-1:1
                s = unit ? _ld(x, sx + (j - 1) * incx) : _ld(x, sx + (j - 1) * incx) * (cj ? conj(A[j, j]) : A[j, j])
                for i in 1:(j - 1)
                    s += el(i, j) * _ld(x, sx + (i - 1) * incx)
                end
                _st!(x, sx + (j - 1) * incx, s)
            end
        else
            @inbounds for j in 1:n
                s = unit ? _ld(x, sx + (j - 1) * incx) : _ld(x, sx + (j - 1) * incx) * (cj ? conj(A[j, j]) : A[j, j])
                for i in (j + 1):n
                    s += el(i, j) * _ld(x, sx + (i - 1) * incx)
                end
                _st!(x, sx + (j - 1) * incx, s)
            end
        end
    end
    return x
end

# x := op(A)⁻¹·x, A triangular (solve). Same parameterization as `_trmv!`.
# A thin router: each kernel family below is called out of line, so every solve pays one light call
# (this body is a size test and the calls) and no kernel's code or placement depends on another's.
# Inlined into one general body, edits confined to one path measured other paths 1-5% apart on Zen4
# and arm64 with their loop instructions unchanged, and potrs U n=8 22% apart; tiny solves also paid
# that body's prologue (six saved registers and a 1408-byte frame on Zen4).
function _trsv!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Integer, A, x, incx::Integer)
    if _l2v_simd_ok(A, x, incx) && eltype(A) <: BlasReal && _strided1(A) && _dense1(x)
        ni = Int(n)
        if ni <= _TRSV_REG_MAX
            GC.@preserve A x begin
                _trsv_reg_n!(up, tr, unit, ni, Ptr{eltype(A)}(pointer(A)), Int(stride(A, 2)), _ptr(x))
            end
            return x
        end
        # T FORMS: the fused F=8 panel sweep (`_trsv_fused8_t!`) is the transpose of what the N forms
        # use — 8 independent dot accumulators over the already-solved region instead of 8 fused
        # axpys — with each full panel's 8×8 diagonal block solved in registers while the triangle is
        # L3-resident (`_trsvt_regtri`). Both triangles take it. Fused over the per-column and blocked
        # kernels, time on Zen4 with the register block:
        #   n            17     32     64    128    256    512   1024   2100   4096
        #   U,non-unit  0.70   0.68   0.75   0.80   0.85   0.96   0.93   0.90   1.00
        #   U,unit      0.75   0.71   0.76   0.81   0.88   0.94   0.95   0.89
        # With the block solved in memory instead, U,non-unit reads 1.15-1.36 at n = 17 to 128: the
        # register block is what makes the sweep pay below n = 300.
        # Lower bound is 2F (two panels): the tall region must span at least one full panel beyond the
        # 8x8 triangle for the fused sweep to amortise it.
        if tr && ni >= 2 * _TRSV_T_F
            # Where the matrix unit runs the transposed product, the blocked path takes the large
            # orders: see `_TRSVT_SME_MIN`.
            if ni >= _TRSVT_SME_MIN && _sme_gemvt_eligible(eltype(A), ni, 1, true, false, A, x, x, 1, 1)
                return @noinline _trsv_blk!(up, true, unit, ni, A, x)
            end
            reg = _trsvt_regtri(eltype(A), ni)
            vt = Val(true); vf = Val(false)
            return reg ? (@noinline _trsv_fused8_t!(up, unit, ni, A, x, vt)) :
                (@noinline _trsv_fused8_t!(up, unit, ni, A, x, vf))
        end
        # N forms above the register kernel's size: the fused F=8 panel sweep (`_trsv_fused8!`), with
        # each full panel's diagonal block solved in registers. It replaces both the per-column kernel
        # and the blocked diagonal-solve + tall-scatter structure. Measured vs the per-column kernel,
        # Zen4 F64, fused/per-column time at n=17 / 32 / 64:
        #   L,unit 0.40 / 0.28 / 0.30   L,non-unit 0.47 / 0.37 / 0.37
        #   U,unit 0.76 / 0.78 / 0.75   U,non-unit 0.91 / 0.76 / 0.78
        # and vs the blocked path, upper/N/non-unit: n=256 1.01×, 512 1.06×, 1024 1.14×, 2048 1.07×.
        if !tr
            vt = Val(true); vf = Val(false)
            return up ? (@noinline _trsv_fused8!(vt, unit, ni, A, x)) :
                (@noinline _trsv_fused8!(vf, unit, ni, A, x))
        end
        # The per-column kernel `_trsv_blk!` takes at these sizes, called directly: through
        # `_trsv_any!` a small solve also paid that general body's prologue.
        ni <= _TRI_NB && return @noinline _trsv_simd!(up, tr, unit, ni, A, x)
    end
    return _trsv_any!(up, tr, cj, unit, n, A, x, incx)
end

# `_trsv!` with `incx = 1` for a caller that must know the diagonal is nonzero before x changes.
# True: every diagonal entry passed `_rcp_screen_ok` (so none is zero) and x holds the bits `_trsv!`
# returns. False: x is as it was, and the caller tests the diagonal and calls `_trsv!`. The diagonal
# is read once: by the register kernel, or here into the reciprocals the panel sweep then uses.
function _trsv_screened!(up::Bool, tr::Bool, unit::Bool, n::Int, A, x)
    _l2v_simd_ok(A, x, 1) && eltype(A) <: BlasReal && _strided1(A) && _dense1(x) || return false
    T = eltype(A)
    GC.@preserve A x begin
        Ap = Ptr{T}(pointer(A)); lda = Int(stride(A, 2))
        n <= _TRSV_REG_MAX && return _trsv_reg_n!(up, tr, unit, n, Ap, lda, _ptr(x), false)
        (tr || unit || n > _TRSV_RRCP_N) && return false
        rcp = _trsv_rrcpbuf(T)
        _trsv_rcp_fill!(rcp, Ap, lda, n) || return false
        vt = Val(true); vf = Val(false)
        up ? (@noinline _trsv_fused8!(vt, false, n, A, x, rcp)) : (@noinline _trsv_fused8!(vf, false, n, A, x, rcp))
    end
    return true
end

@noinline function _trsv_any!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Integer, A, x, incx::Integer)
    if _l2v_simd_ok(A, x, incx)
        return _trsv_blk!(up, tr, unit, Int(n), A, x)
    end
    _l2vc_ok(A, x, incx) && return _trsv_cmplx_blk!(up, tr, cj, unit, Int(n), A, x)
    _l2vp_ok(A, x, incx) && return _trsv_cmplx_blk!(up, tr, false, unit, Int(n), A, x)   # dual: 'C' == 'T'
    n = Int(n); sx = _start(n, incx)
    el = (i, j) -> cj ? conj(A[i, j]) : A[i, j]
    if !tr                                       # solve A·x = b
        if up
            @inbounds for j in n:-1:1
                unit || _st!(x, sx + (j - 1) * incx, _ld(x, sx + (j - 1) * incx) / A[j, j])
                xj = _ld(x, sx + (j - 1) * incx)
                for i in 1:(j - 1)
                    _st!(x, sx + (i - 1) * incx, _ld(x, sx + (i - 1) * incx) - xj * A[i, j])
                end
            end
        else
            @inbounds for j in 1:n
                unit || _st!(x, sx + (j - 1) * incx, _ld(x, sx + (j - 1) * incx) / A[j, j])
                xj = _ld(x, sx + (j - 1) * incx)
                for i in (j + 1):n
                    _st!(x, sx + (i - 1) * incx, _ld(x, sx + (i - 1) * incx) - xj * A[i, j])
                end
            end
        end
    else                                         # solve op(A)ᵀ·x = b
        if up
            @inbounds for j in 1:n
                s = _ld(x, sx + (j - 1) * incx)
                for i in 1:(j - 1)
                    s -= el(i, j) * _ld(x, sx + (i - 1) * incx)
                end
                unit || (s /= (cj ? conj(A[j, j]) : A[j, j]))
                _st!(x, sx + (j - 1) * incx, s)
            end
        else
            @inbounds for j in n:-1:1
                s = _ld(x, sx + (j - 1) * incx)
                for i in (j + 1):n
                    s -= el(i, j) * _ld(x, sx + (i - 1) * incx)
                end
                unit || (s /= (cj ? conj(A[j, j]) : A[j, j]))
                _st!(x, sx + (j - 1) * incx, s)
            end
        end
    end
    return x
end

# ── Force-knob env reads, hoisted out of the hot paths ──────────────────────────────────────────────
# Called once from `__init__`. Each Ref is already seeded with its no-env default at precompile time,
# so this only ever OVERRIDES — a build where `__init__` has not run still behaves correctly, which the
# OncePerProcess these replace could not claim (it would have run the resolver on first touch).
# Every write is `@static`-gated on the same pin as its accessor: a pinned/trim build must not compile
# the env read at all (it is `get(ENV, ...)`, i.e. string+dict work landing in `__init__`), which is the
# same reason the OncePerProcess was gated. `PUREBLAS_FORCE_<knob>` is INSTRUMENTATION ONLY — it exists
# so "force this arm, run the gate" stays a ~10 min loop instead of a source edit + commit + fleet sync,
# which is exactly what converting a knob to Derive costs you (measured on axpy_band, 2026-08-19).
function _init_force_knobs!()
    # The converted-knob overrides (cpuinfo.jl `_FK_NAMES`). One ENV read each, here and nowhere else.
    for n in _FK_NAMES
        _FK[n][] = _force_knob(n)
    end
    @static if isnothing(_GEMVN_MINNER_PREF)
        f = _force_knob("gemvn_minner")
        f >= 0 && (_GEMVN_MINNER_REF[] = f != 0)
    end
    @static if isnothing(_GEMVT_U_PREF)
        f = _force_knob("gemvt_u")
        # 0 ⇒ register-preload arm (-1); >=1 ⇒ that unroll, capped to fit `_NVREG`; <0 ⇒ keep default.
        if f == 0
            _GEMVT_U_REF[] = -1
        elseif f >= 1
            _GEMVT_U_REF[] = min(f, _gemvt_u_max(4))
        end
    end
    @static if isnothing(_GEMVT_PF_PREF)
        f = _force_knob("gemvt_pf")
        f >= 0 && (_GEMVT_PF_REF[] = f)
    end
    @static if isnothing(_GEMVT_NC_PREF)
        # ONLY the candidate set — the Val ladder branches at 4/8/16, so any other value would land on
        # a neighbour and be recorded under a label it never ran (trap (1) in `_gemv_t_simd!`).
        f = _force_knob("gemvt_nc")
        f in _GEMVT_NC_CANDIDATES && (_GEMVT_NC_REF[] = f)
    end
    @static if isnothing(_GEMVT_DEEP_PREF)
        f = _force_knob("gemvt_deep")
        f >= 0 && (_GEMVT_DEEP_REF[] = f)
    end
    @static if isnothing(_TRMV_FUSED_MIN_PREF)
        _TRMV_FUSED_MIN_REF[] = _force_knob("trmv_fused_min")
    end
    # simd_kernels.jl's complex-axpy width (Derive tier; this only forces it for A/B).
    @static if isnothing(_ZAXPY_NARROW_PREF)
        f = _force_knob("zaxpy_narrow")
        f >= 0 && (_ZAXPY_NARROW_REF[] = f != 0)
    end
    # gemv-T route mode. Mode 2 (per-column everywhere) is reachable ONLY here or by Pin — nothing
    # ships it, and the deleted duel could not resolve it either.
    @static if isnothing(_GEMVT_PERSCAN_PREF)
        f = _force_knob("gemvt_perscan")
        f >= 0 && (_GEMVT_PERSCAN_REF[] = f)
    end
    return
end
