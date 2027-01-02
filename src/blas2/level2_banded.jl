# BLAS Level-2 band storage: gbmv (general), sbmv/hbmv (symmetric/Hermitian), tbmv/tbsv (triangular
# mul/solve). A's band is packed column-by-column into AB (column-major, leading dim ldb). Each AB
# column holds that matrix-column's band entries CONTIGUOUSLY, so these reduce to the per-column
# kernels (`_axpy_simd!`, `_dot_simd`, `_symv_col!`) over the band segment. Banded work is O(n·band)
# (cheap); real dense unit-stride → SIMD, else generic (complex/strided/AD).
#
# AB layout (1-based AB row of A[i,j]):
#   gbmv (kl sub, ku super):        AB[ku+1+i-j, j]   for max(1,j-ku) ≤ i ≤ min(m,j+kl)
#   uplo='U' band (k super-diags):  AB[k+1+i-j, j]    for max(1,j-k) ≤ i ≤ j      (diag at AB[k+1,j])
#   uplo='L' band (k sub-diags):    AB[1+i-j, j]      for j ≤ i ≤ min(n,j+k)      (diag at AB[1,j])

# ── gbmv: y := α·op(A)·x + β·y, A general banded (m×n) ──────────────────────────────────────────
# gbmv-N: band ≤ CONV_MAX → convolution kernel (keeps y in registers, re-reads AB ~band/W times via
# masked loads); wider band → per-column axpy (reads AB once, re-streams cache-resident y). On W=8 the
# masked conv wins up to band 48; on AVX2 (W=4) the masked-load conv loses to axpy above band ~17
# (measured crossover conv 1.05→axpy 1.09 at band 25, stable across n=256…4096). Overridable per machine.
# ⚠ THE FORMULA HAS NO BRANCH FOR W=2 and lands such a machine in the wide-vector case by default.
# Checked on an M6 rather than left to chance: at band 33 the convolution runs 27-32 GB/s and the
# per-column axpy 4.6-5.2, a 6x margin, because a 33-element axpy per column is nearly all call
# overhead. So the default is right here too, for a different reason than it is right at W=8.
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 20 : 48`
const _GBMV_CONV_MAX = @load_preference("gbmv_conv_max", _vwidth(Float64) == 4 ? 20 : 48)::Int

# THE THREADED BAND LIMIT, WHICH IS A DIFFERENT QUESTION FROM THE SERIAL ONE ABOVE. `_GBMV_CONV_MAX`
# answers "which arm is faster on one core"; this answers "is the convolution arm still worth taking
# when a row split is available", and the two have different answers because only convolution can be
# split. A row split makes it 2.8-3.7x faster and makes the per-column axpy 0.31-0.35x, i.e. 3x
# SLOWER, so declining the pool whenever the SERIAL cut prefers axpy left gbmvN unthreaded on AVX2 at
# the gate's band of 33 while the vendor threads its own — a threaded gate of 0.37, PureBLAS on one
# core against six.
#
# PHYSICAL CRITERION: the convolution arm re-reads A about `band / W` times (it tiles the output into
# W-row blocks and sweeps every column reaching each block), so its serial penalty tracks `band / W`
# and nothing else. Threading has to recover that penalty. Measured on Zen3 (Zen3, W=4, n=2048,
# freq-locked, both arms in one process on shared operands, `Measure.ab` rotating them), conv relative
# to axpy and the penalty it implies:
#
#     band    band/W   conv/axpy   penalty      band    band/W   conv/axpy   penalty
#       13      3.2      0.9914     1.01x         65     16.2      0.6350     1.57x
#       21      5.2      1.1992     0.83x         81     20.2      0.6242     1.60x
#       33      8.2      0.8594     1.16x         97     24.2      0.5913     1.69x
#       49     12.2      0.7588     1.32x
#
# (band 13 is at or under the serial cut, so both arms resolve to convolution there and the 0.9914 is
# a null control.) The penalty PLATEAUS near 1.7x by `band/W` ≈ 20 and never approaches the 2.8x a
# split recovers, so threading-with-convolution beats serial-with-axpy at every band measured. At
# band 21 convolution is outright faster serially too, which says the serial cut is slightly
# conservative — left alone, because moving it is a separate question with a separate measurement.
#
# The bound is the measured range and not an extrapolation of it: `band/W <= 24` is exactly as far as
# the table goes. The gate's band of 33 sits at 8.2, comfortably inside on every box.
# PDM: Derived — formula over `_vwidth`, physical criterion is the arm's `band/W` A-re-read factor. | tune: candidate
const _GBMV_MT_BAND_MAX = @load_preference("gbmv_mt_band_max", 24 * _vwidth(Float64))::Int

# gbmv-N "convolution" kernel: tile the OUTPUT y into W-row blocks kept in ONE register (no y-window
# re-stream, unlike per-column which re-reads the overlapping window ~band times). For each column
# touching the block, FMA a contiguous masked AB-segment scaled by x[j]. Best for narrow/medium band
# (A is re-read ~band/W times — cheap there; per-column wins once band ≫ W). y must be pre-scaled by β.
@inline _gbmv_conv!(m::Int, n::Int, kl::Int, ku::Int, α::T, AB, x, y) where {T <: BlasReal} =
    _gbmv_conv!(m, n, kl, ku, α, AB, x, y, 0, m)

# `[ib0, ib1)` IS THE OUTPUT ROW BAND, and this kernel was already shaped for one: the `i0` loop
# sweeps output blocks of W rows, each loading its own pre-scaled `y` slice, accumulating every column
# that reaches it, then storing back. A band therefore only moves where that loop starts and stops —
# every block's column sweep, masks included, is exactly what the unsplit call performs. So a row-band
# split is BIT-IDENTICAL with no partial buffer and nothing to fold, which is what makes banded
# gbmv-N cheap to thread where `symv` was not: a band of a BANDED matrix needs only the columns within
# `kl + ku` of its own rows, not a strided sweep of whole rows.
#
# `m` stays the WHOLE row count, because `jlo`/`jhi` and the lane masks are expressed against it. And
# the conv-versus-axpy choice in `_gbmv_n_simd!` keys on `kl + ku + 1` alone, which a row split cannot
# move — so unlike the gemv pair this op needs no route token at all.
@inline function _gbmv_conv!(
        m::Int, n::Int, kl::Int, ku::Int, α::T, AB, x, y, ib0::Int, ib1::Int
    ) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); b = kl + ku + 1
    lanes = Vec{W, Int}(ntuple(l -> l - 1, Val(W)))
    # `_carrier_arr`, NOT `_carrier`: `y` ARRIVES AS A RAW `Ptr` from a threaded chunk (and from the
    # C-ABI entry), and a pointer carries no bounds to check — `_vstc!` would hand it to
    # `checkbounds(::Ptr, ::UnitRange)`, which has no method. That is a MethodError inside a pool
    # worker, so it surfaces as a dead worker and a driver stuck in its join; CI reported it as
    # signal 11. Release builds never saw it because `_CHECKED` is false there and both helpers yield
    # `nothing` — it is only reachable under `--check-bounds=yes`, which is exactly what CI runs.
    # `_carrier_arr` is the existing helper for this: it is `nothing` whenever `y isa Ptr`.
    yc = _carrier_arr(y)  # `nothing` in release — see the register-pressure note on `_gbt_one!`
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y); ldb = stride(AB, 2)
        i0 = ib0
        @inbounds while i0 < ib1
            mm = min(W, ib1 - i0); orow = lanes < mm
            acc = vload(V, yp + i0 * sz, orow)              # pre-scaled y-block (β·y)
            jlo = max(1, i0 + 1 - kl); jhi = min(n, i0 + mm + ku)
            # ⚠ THE LANE MASK IS COMPLETE FOR ALMOST EVERY COLUMN, so it is not rebuilt for them.
            # With `r1 = ku + i0 + 2 - j` the mask covers every lane exactly while `1 <= r1 <= b-W+1`,
            # and over the j range that reaches one output block r1 sweeps 0..b — so only the two ends
            # need masking and the b-W+1 columns between them do not. Rebuilding it throughout costs
            # two compares and two ANDs on a `Vec{W,Int}` per column, amortized over W elements: on a
            # 512-bit machine that is cheap and on a 128-bit one it is most of the work. Splitting the
            # sweep into masked head, unmasked middle and masked tail measured 1.77x on an M6
            # (26.6 -> 46.9 GB/s at n=2048, band 33, W=2), bit-identical.
            #
            # The middle's unmasked `vload` is in bounds by the same inequality that makes the mask
            # full: `1 <= r1` puts its first row at or after the top of the band column, and
            # `r1 <= b-W+1` puts its last at or before the bottom.
            #
            # The m-tail block keeps `orow` partial, so it takes the masked path throughout.
            #
            # ⚠ 44-46 GB/s IS THE W=2 CEILING FOR THIS SHAPE, NOT A TUNING DEFICIT. The rate is FLAT
            # across n — 46 GB/s at n=128 through 44 at n=2048, band 33 — which is what a
            # structure-bound loop looks like, and it is 0.56-0.61x of a two-stream `_dot_simd` on the
            # same byte count. The loop is not wasting bandwidth: each band element is vloaded exactly
            # once (33 vloads of W elements per output block of W, against 33*n*W/W useful elements),
            # so there is no line amplification to recover. At n=2048 the 33792 vector operations take
            # 12.35 us, which is 1.57 cycles each, or 1.27 elements per cycle at W=2 — the limit for
            # 128-bit lanes with this dependency structure. Consecutive output blocks are independent,
            # which is what lets the machine reach it despite the 33-deep accumulator chain.
            #
            # So the next step for this op is WIDER LANES, not a better sweep: eight doubles per
            # operation instead of two, with one ZA drain per output block. Nothing in the masking or
            # the blocking is worth another pass.
            # ⚠ THE THREE RANGES MUST PARTITION, NEVER OVERLAP. Unclamped the full-mask window is
            # [ku+i0+1-b+W, ku+i0+1], which runs BACKWARDS when the band is narrower than the vector:
            # at b < W-1 its start passes its end, the head then reaches beyond where the tail begins,
            # and the shared columns are accumulated TWICE. Float64 cannot reach it (W=2 would need
            # b<1) but Float32 can — kl=ku=0 at W=4 gives b=1 — and it is wrong answers, not a
            # slowdown. Clamping `hi2` up to `lo2-1` makes the middle empty instead.
            lo2 = mm == W ? min(max(jlo, ku + i0 + 2 - (b - W + 1)), jhi + 1) : jhi + 1
            hi2 = mm == W ? max(lo2 - 1, min(jhi, ku + i0 + 1)) : jhi
            # A lane that a column does not reach keeps its value: the product with the zero a
            # masked load leaves there is NaN for an infinite x[j].
            for j in jlo:(lo2 - 1)
                r1 = ku + i0 + 2 - j                        # AB row (1-based) for output row i0+1
                msk = orow & (lanes >= (1 - r1)) & (lanes <= (b - r1))
                av = vload(V, Ap + ((r1 - 1) + (j - 1) * ldb) * sz, msk)
                acc = vifelse(msk, muladd(V(α * unsafe_load(xp, j)), av, acc), acc)
            end
            for j in lo2:hi2
                r1 = ku + i0 + 2 - j
                av = vload(V, Ap + ((r1 - 1) + (j - 1) * ldb) * sz)
                acc = muladd(V(α * unsafe_load(xp, j)), av, acc)
            end
            for j in (hi2 + 1):jhi
                r1 = ku + i0 + 2 - j
                msk = orow & (lanes >= (1 - r1)) & (lanes <= (b - r1))
                av = vload(V, Ap + ((r1 - 1) + (j - 1) * ldb) * sz, msk)
                acc = vifelse(msk, muladd(V(α * unsafe_load(xp, j)), av, acc), acc)
            end
            _vstc!(yc, yp, i0, mm, acc, orow)   # mm = ACTIVE lanes, not W (masked tail is legitimate)
            i0 += W
        end
    end
    return y
end

# gbmv-N window kernel: W columns per pass, and the rows they reach stay in registers. The W columns
# j … j+W-1 reach rows j-ku … j+W-1+kl, which are `NV = cld(b + W - 1, W)` vectors ("slots") counted
# from row j-ku. A pass adds each column to every slot it reaches, stores the top slot, which no later
# column reaches, and moves every other slot up by one, so a row is loaded once and stored once. Each
# row receives its columns in ascending order, one fused multiply-add per column, exactly as in the
# convolution kernel and the per-column arm: the three agree bit for bit.
#
# A column covers only some lanes of its first and last slot. There the product is formed on the
# whole vector and the lanes the column does not reach keep their value; what the load brings into
# those lanes is the neighboring column's band (up to W-1 elements before the column, up to W-1 after
# it), so a pass at column j reads up to column j+2W-2.
#
# The convolution kernel runs one accumulator per W rows through all b columns in turn, so it is
# bound by the latency of the multiply-add; here the NV slots are NV independent chains. Apple
# (two lanes), Float64, kl = ku = 16, time of the convolution kernel over time of this one, order
# 64 | 128 | 1000 | 2048: 2.0 | 2.8 | 2.9 | 3.0. Not measured at wider vectors, hence the literal.
# PDM: Literal — on where a Float64 vector has two lanes; measured on one Apple part, table above. It acts on two-lane element types only. | tune: candidate
const _GBMV_WIN = @load_preference("gbmv_win", _vwidth(Float64) == 2)::Bool

# Widest band of the window kernel: the slots, one broadcast per column of a pass and one product
# must fit the vector registers, NV + W + 1 <= _NVREG.
# PDM: Derived — formula over `_NVREG` and `_vwidth`.
@inline _gbmv_win_bmax(::Type{T}) where {T} = (W = _vwidth(T); W * (_NVREG - W - 1) - (W - 1))

# Passes at columns j, j+W, … <= jlast for band `B`; returns the first column not done. The caller
# guarantees for every pass: j > ku, j + 2W - 2 <= n and j - ku + W*NV - 1 <= m.
@generated function _gbmv_win_pass!(
        yp::Ptr{T}, Ap::Ptr{T}, xp::Ptr{T}, α::T, ku::Int, ldb::Int, j::Int, jlast::Int, ::Val{B}
    ) where {T <: BlasReal, B}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); NV = cld(B + W - 1, W)
    acc = [Symbol(:acc, s) for s in 0:(NV - 1)]
    pass = Expr(:block)
    for c in 0:(W - 1)
        push!(pass.args, :($(Symbol(:v, c)) = $V(α * unsafe_load(xp, j + $c))))
    end
    push!(pass.args, :($(acc[NV]) = vload($V, q + $((NV - 1) * W * sz))))
    for c in 0:(W - 1), s in 0:(NV - 1)
        cov = ntuple(l -> 0 <= W * s + (l - 1) - c < B, W)      # lanes of slot s that column c reaches
        any(cov) || continue
        t = :(muladd($(Symbol(:v, c)), vload($V, cp + $((W * s - c) * sz) + $c * cs), $(acc[s + 1])))
        if !all(cov)
            t = :(shufflevector($(acc[s + 1]), $t, Val($(ntuple(l -> cov[l] ? W + l - 1 : l - 1, W)))))
        end
        push!(pass.args, :($(acc[s + 1]) = $t))
    end
    push!(pass.args, :(vstore($(acc[1]), q)))
    append!(pass.args, [:($(acc[s]) = $(acc[s + 1])) for s in 1:(NV - 1)])
    return quote
        q = yp + (j - ku - 1) * $sz; cs = ldb * $sz; cp = Ap + (j - 1) * cs
        $([:($(acc[s + 1]) = vload($V, q + $(s * W * sz))) for s in 0:(NV - 2)]...)
        while j <= jlast
            $pass
            j += $W; q += $(W * sz); cp += $W * cs
        end
        $([:(vstore($(acc[s + 1]), q + $(s * W * sz))) for s in 0:(NV - 2)]...)
        return j
    end
end

# The band is a run-time value and the kernel is compiled per band: one comparison chain.
@generated function _gbmv_win_sel!(
        yp::Ptr{T}, Ap::Ptr{T}, xp::Ptr{T}, α::T, ku::Int, ldb::Int, j::Int, jlast::Int, b::Int
    ) where {T <: BlasReal}
    ex = :(j)
    for B in _gbmv_win_bmax(T):-1:1
        ex = :(b == $B ? _gbmv_win_pass!(yp, Ap, xp, α, ku, ldb, j, jlast, Val($B)) : $ex)
    end
    return ex
end

# Last column a pass may start at: it reads up to column j+2W-2 and holds rows up to j-ku+W*NV-1.
@inline _gbmv_win_jmax(W::Int, m::Int, n::Int, kl::Int, ku::Int) =
    min(n - 2W + 2, m + ku - W * cld(kl + ku + W, W) + 1)

# The window kernel takes a call when the band fits the registers and at least one pass runs.
@inline _gbmv_win_ok(::Type{T}, m::Int, n::Int, kl::Int, ku::Int) where {T} =
    _GBMV_WIN && _vwidth(T) == 2 && kl + ku + 1 <= _gbmv_win_bmax(T) &&
    ku + 1 <= _gbmv_win_jmax(_vwidth(T), m, n, kl, ku)

# One column whose rows the matrix edge may cut.
@inline function _gbmv_col!(y, yp::Ptr{T}, AB, Ap::Ptr{T}, xp::Ptr{T}, α::T, m::Int, kl::Int, ku::Int, ldb::Int, j::Int) where {T <: BlasReal}
    ilo = max(1, j - ku); len = min(m, j + kl) - ilo + 1
    len <= 0 && return nothing
    p = _seg(AB, Ap, (ku + ilo - j) + (j - 1) * ldb, len); q = _seg(y, yp, ilo - 1, len)
    a = α * unsafe_load(xp, j)
    @simd ivdep for t in 1:len
        unsafe_store!(q, muladd(a, unsafe_load(p, t), unsafe_load(q, t)), t)
    end
    return nothing
end

# Columns 1 … ku and the last columns are cut by the matrix edge and go one at a time; the columns
# between them go through the passes. All in ascending order.
@inline function _gbmv_win!(m::Int, n::Int, kl::Int, ku::Int, α::T, AB, x, y) where {T <: BlasReal}
    W = _vwidth(T); b = kl + ku + 1; NV = cld(b + W - 1, W)
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y); ldb = stride(AB, 2)
        j0 = ku + 1; jmax = _gbmv_win_jmax(W, m, n, kl, ku)          # first and last start of a pass
        for j in 1:min(n, ku)
            _gbmv_col!(y, yp, AB, Ap, xp, α, m, kl, ku, ldb, j)
        end
        j = j0
        if j0 <= jmax
            jlast = j0 + ((jmax - j0) ÷ W) * W
            _seg(y, yp, 0, jlast - ku - 1 + W * NV)                   # extents of all passes
            _seg(AB, Ap, (j0 - 1) * ldb, (jlast + W - 1 - j0) * ldb + b + W - 1)
            j = _gbmv_win_sel!(yp, Ap, xp, α, ku, ldb, j0, jlast, b)
        end
        while j <= n
            _gbmv_col!(y, yp, AB, Ap, xp, α, m, kl, ku, ldb, j); j += 1
        end
    end
    return y
end

# gbmv-T narrow band (band < SIMD width): scalar-accumulate per-column dot. `_dot_simd` forces a
# 4-accumulator + horizontal-sum-of-zeros that's pure overhead for a sub-W dot; letting LLVM size the
# reduction to the (tiny) band — scalar, no horizontal sum — is faster. (Wider band → `_dot_simd`.)
# gbmv-N (y pre-scaled by β): conv kernel for narrow band, per-column axpy for wide.
@inline _gbmv_n_simd!(m::Int, n::Int, kl::Int, ku::Int, α::T, AB, x, y) where {T <: BlasReal} =
    _gbmv_n_simd!(m, n, kl, ku, α, AB, x, y, 0, m)

# Row band `[ib0, ib1)`, one-based rows `ib0+1 … ib1`. The wide-band arm is a COLUMN loop, so the band
# is applied by clamping each column's output extent rather than by bounding the loop: column `j`
# writes rows `[max(1, j-ku), min(m, j+kl)]`, and this worker keeps only the part inside its own band.
# Each `y[i]` therefore still accumulates over the same columns in the same ascending order as the
# unsplit sweep — bit-identical — and the bands are write-disjoint, so no partial is needed.
#
# A worker does walk columns whose extent misses its band entirely and skips them; the cost is the
# `kl + ku` columns of overlap at each boundary, which is negligible against a band block many
# thousands of columns wide.
#
# TWO ARM CHOICES, AND ONLY ONE OF THEM IS SAFE BY ITSELF. This kernel's own conv-vs-wide branch reads
# `kl + ku + 1`, which no split can move. The wide arm's nested `_axpy_simd!` routes on the length it
# is handed, and a band CLAMPS the boundary columns' extents — so it gets the column's UNDIVIDED
# extent as `nroute`, per the rule `_axpy_simd!` states for itself: a partitioned caller passes the
# whole problem's length and computes on its slice.
@inline function _gbmv_n_simd!(
        m::Int, n::Int, kl::Int, ku::Int, α::T, AB, x, y, ib0::Int, ib1::Int
    ) where {T <: BlasReal}
    # A ROW-BAND CALL TAKES THE CONVOLUTION ARM WHATEVER THE BAND. Only this arm can be threaded: a
    # row split makes it 2.8-3.7x faster and makes the per-column axpy below 3x SLOWER, so the pool is
    # only ever asked for when the convolution arm is what will run. `ib0 > 0 || ib1 < m` is exactly
    # the "this is a worker's band" test — the serial entry passes `0, m`.
    #
    # ⚠ THIS IS SAFE ONLY BECAUSE THE TWO ARMS ARE BITWISE IDENTICAL, which is measured, not assumed:
    # both walk columns in ascending `j`, so every `y[i]` sees its terms in the same order and the
    # rounding cannot differ. 1260 comparisons over both parities of each dimension, square and
    # rectangular, bands from 5 to 49, asymmetric `kl != ku`, and alphas that are not powers of two —
    # all identical under `reinterpret`. `test/level2_tests.jl` gates it, because req#11 now rests on
    # it: the lost-claim path runs the unsplit entry and therefore the OTHER arm from the winner's
    # workers, and that is only permissible while the two agree bit for bit.
    band = ib0 > 0 || ib1 < m
    !band && _gbmv_win_ok(T, m, n, kl, ku) && return _gbmv_win!(m, n, kl, ku, α, AB, x, y)
    ((kl + ku + 1) <= _GBMV_CONV_MAX || band) &&
        return _gbmv_conv!(m, n, kl, ku, α, AB, x, y, ib0, ib1)
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y); ldb = stride(AB, 2); sz = sizeof(T)
        @inbounds for j in 1:n
            ulo = max(1, j - ku); uhi = min(m, j + kl)            # the column's UNDIVIDED extent
            ilo = max(ulo, ib0 + 1); ihi = min(uhi, ib1); len = ihi - ilo + 1
            len <= 0 && continue
            # SEGMENT VALIDATION (2026-08-17). Both operands are built here and handed to a shared
            # kernel as raw Ptrs — `_axpy_simd!` cannot see past them, which is why the per-store
            # carrier approach could not cover this write at all. `_seg` validates each extent at the
            # point the offset arithmetic happens; in release it IS the pointer arithmetic it replaces.
            segp = _seg(AB, Ap, (ku + ilo - j) + (j - 1) * ldb, len)
            _axpy_simd!(len, α * unsafe_load(xp, j), segp, _seg(y, yp, ilo - 1, len), 0, uhi - ulo + 1)
        end
    end
    return y
end
# Complex gbmv-N: each column is a complex axpy of α·x[j] into the band segment of y (mirrors the real
# kernel with `_axpy_cmplx_simd!`). y pre-scaled by β outside; kernel accumulates. `sz` is the COMPLEX
# element size (band segments are contiguous complex runs); pointers reinterpreted to the real type.
@inline function _gbmv_n_cmplx_simd!(m::Int, n::Int, kl::Int, ku::Int, α::T, AB, x, y) where {T <: BlasComplex}
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y)   # Ptr{Complex} (kernel reinterprets via _reptr)
        ldb = stride(AB, 2); sz = sizeof(T)                  # complex element size (bytes)
        @inbounds for j in 1:n
            ilo = max(1, j - ku); ihi = min(m, j + kl); len = ihi - ilo + 1
            len <= 0 && continue
            c = α * unsafe_load(xp, j)                        # complex scalar α·x[j]
            (real(c) == 0 && imag(c) == 0) && continue
            segp = _seg(AB, Ap, (ku + ilo - j) + (j - 1) * ldb, len)
            _axpy_cmplx_simd!(len, real(c), imag(c), segp, _seg(y, yp, ilo - 1, len))
        end
    end
    return y
end

# One gbmv-T column dot (band of column j against x). Plain function (not a closure) so the 4-column
# unroll below stays allocation-free.
@inline function _gbt_dot(Ap::Ptr{T}, xp::Ptr{T}, ldb::Int, sz::Int, m::Int, kl::Int, ku::Int, j::Int) where {T <: BlasReal}
    ilo = max(1, j - ku); ihi = min(m, j + kl)
    return ihi < ilo ? zero(T) : _dot_simd(ihi - ilo + 1, Ap + ((ku + ilo - j) + (j - 1) * ldb) * sz, xp + (ilo - 1) * sz, T)
end

# One gbmv-T column j with β fused.
#
# `y` is the CARRIER for the store's bounds check and is otherwise unused — never indexed through.
#
# ⚠ PASS IT AS `_carrier(y)`, NEVER AS `y`. MEASURED 2026-08-17, Zen3 (AVX2), controlled
# same-box back-to-back A/B, `op=gbmvN arms=pb`:
#     pre-migration 6ae9ee9  gate 0.879
#     carrier passed raw     gate 0.862      <- 1.9% REGRESSION
# AVX2 has 16 vector registers to AVX-512's 32, and `_gbmv_t_conv_block!` already holds W
# accumulators plus the x super-window — it sits near the register ceiling (see kb
# register-ceiling-vs-structure). One extra live argument is free at 32 registers and spills at 16,
# which is why Zen4 measured byte-identical and Zen3 did not. `_carrier` folds the argument to
# `nothing` in release, so it specializes to a singleton with no live range and the budget is
# restored. Verifying byte-identity on ONE µarch does not generalize across vector widths.
# Threading it here rather than leaving the helper on a bare `Ptr` is the point of the migration: this
# store is the one that writes to `y`, and on trans='T' `y` has length n while the loop bounds are
# derived from m — the exact confusion that produced the OOB write fixed in 186f63f.
@inline function _gbt_one!(y, yp::Ptr{T}, Ap::Ptr{T}, xp::Ptr{T}, ldb::Int, sz::Int, m::Int, kl::Int, ku::Int, α::T, β::T, j::Int) where {T <: BlasReal}
    s = _gbt_dot(Ap, xp, ldb, sz, m, kl, ku, j)
    _stc!(y, yp, j, (iszero(β) ? zero(T) : β * unsafe_load(yp, j)) + α * s)
    return nothing
end

# gbmv-T convolution block (BLASFEO-style): W full-band interior columns j..j+W-1 at once. Load the
# overlapping x super-window ONCE per band-chunk; each column's W-slice is a register SHIFT
# (shufflevector by immediate c) — x is reused from registers, never re-read (the per-column dot's
# weakness at wide band). AB streamed contiguous. Caller guarantees the super-window is in bounds
# (columns ku+1 … n-kl-2W). β fused. Last band-chunk masked (band not a multiple of W).
@generated function _gbmv_t_conv_block!(
        y, yp::Ptr{T}, Ap::Ptr{T}, xp::Ptr{T}, ldb::Int, sz::Int,
        b::Int, ku::Int, α::T, β::T, j::Int, ::Val{W}
    ) where {T, W}
    V = Vec{W, T}
    body = quote end
    for c in 0:(W - 1)
        push!(body.args, :($(Symbol(:acc, c)) = zero($V)))
    end
    fb = quote end
    push!(fb.args, :(xb = (j - ku - 1) + p))
    push!(fb.args, :(sv0 = vload($V, xp + xb * sz)))
    push!(fb.args, :(sv1 = vload($V, xp + (xb + $W) * sz)))
    for c in 0:(W - 1)
        sh = Expr(:tuple, (c:(c + W - 1))...)
        push!(fb.args, :($(Symbol(:a, c)) = vload($V, Ap + (p + (j + $c - 1) * ldb) * sz)))
        push!(fb.args, :($(Symbol(:acc, c)) = muladd($(Symbol(:a, c)), shufflevector(sv0, sv1, Val($sh)), $(Symbol(:acc, c)))))
    end
    push!(
        body.args, :(
            nf = b - rem(b, $W); p = 0; while p < nf
                $fb; p += $W
            end
        )
    )
    mb = quote end
    push!(mb.args, :(lanes = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...)))))
    push!(mb.args, :(msk = lanes < (b - nf)))
    push!(mb.args, :(xb = (j - ku - 1) + nf))
    push!(mb.args, :(sv0 = vload($V, xp + xb * sz)))
    push!(mb.args, :(sv1 = vload($V, xp + (xb + $W) * sz)))
    for c in 0:(W - 1)
        sh = Expr(:tuple, (c:(c + W - 1))...)
        push!(mb.args, :($(Symbol(:a, c)) = vload($V, Ap + (nf + (j + $c - 1) * ldb) * sz, msk)))
        # A lane past the band takes zero for x: x there belongs to rows the column does not reach,
        # and its product with the zero of the masked load is NaN when that x is infinite. The
        # select sits on x, outside the chain of sums.
        push!(mb.args, :($(Symbol(:acc, c)) = muladd($(Symbol(:a, c)), vifelse(msk, shufflevector(sv0, sv1, Val($sh)), zero($V)), $(Symbol(:acc, c)))))
    end
    push!(
        body.args, :(
            if rem(b, $W) != 0
                $mb
            end
        )
    )
    # The W output stores. `y` is the carrier for the bounds check (never indexed through). THIS is the
    # block whose loop bound was wrong in 186f63f — the caller's `chi` let `j` run past `y`'s length on
    # rectangular m > n, and these stores are what went off the end. Each writes exactly one element, so
    # the check is per-column: no mask, no span.
    for c in 0:(W - 1)
        push!(body.args, :(_stc!(y, yp, j + $c, (iszero(β) ? zero($T) : β * unsafe_load(yp, j + $c)) + α * sum($(Symbol(:acc, c))))))
    end
    push!(body.args, :(return nothing))
    return body
end

# gbmv-T with β FUSED (overwrite for β=0, no separate _scale_y! pass — that pass is ~1/band of the
# work, dominant for narrow band). Narrow band (< W): scalar dot (no horizontal sum). Wider: _dot_simd.
@inline function _gbmv_t_simd!(m::Int, n::Int, kl::Int, ku::Int, α::T, AB, x, β::T, y) where {T <: BlasReal}
    yc = _carrier(y)      # MUST be _carrier, not y — 1.9% AVX2 regression otherwise (see _gbt_one!)
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y); ldb = stride(AB, 2); sz = sizeof(T)
        if (kl + ku + 1) < _vwidth(T)
            @inbounds for j in 1:n
                ilo = max(1, j - ku); ihi = min(m, j + kl); base = (ku + ilo - j) + (j - 1) * ldb; s = zero(T)
                for i in ilo:ihi
                    s = muladd(unsafe_load(Ap, base + (i - ilo) + 1), unsafe_load(xp, i), s)
                end
                _stc!(yc, yp, j, (iszero(β) ? zero(T) : β * unsafe_load(yp, j)) + α * s)
            end
        else   # wide band: conv (BLASFEO-style x-reuse) on full-band interior, per-column elsewhere
            # BUG FIX 2026-08-16 — OUT-OF-BOUNDS WRITE on RECTANGULAR m > n. `chi` bounds the conv-block
            # loop, and TWO separate limits apply, one per operand:
            #   * x super-window (READ): the block loads up to x[j+kl+2W]  ⇒  j ≤ m - kl - 2W
            #   * y block (WRITE): the block stores y[j .. j+W-1], and for trans='T' `y` has length n
            #     (NOT m)                                                  ⇒  j + W - 1 ≤ n
            # Only the first was applied. On SQUARE input `m - kl - 2W ≤ n` holds automatically, which is
            # why every existing test passed — all wide-band cases were square. With m=96, n=40, kl=15,
            # W=8 the old bound gave chi=65, so blocks ran to j=58 and wrote y[41..65]: 25 elements past
            # the end of a 40-element array. Silent heap corruption — the segfault surfaced later, in an
            # unrelated reduction over the corrupted result. `_gbmv_t_conv_block!`'s own docstring states
            # the contract as "columns ku+1 … n-kl-2W", so the code contradicted its documentation.
            W = _vwidth(T); b = kl + ku + 1; clo = ku + 1
            chi = min((m - kl) - 2W, n - W + 1)
            j = 1
            @inbounds if chi >= clo + W - 1     # at least one conv block fits in-bounds
                while j < clo
                    _gbt_one!(yc, yp, Ap, xp, ldb, sz, m, kl, ku, α, β, j); j += 1
                end
                while j + W - 1 <= chi
                    _gbmv_t_conv_block!(yc, yp, Ap, xp, ldb, sz, b, ku, α, β, j, Val(W)); j += W
                end
            end
            @inbounds while j <= n
                _gbt_one!(yc, yp, Ap, xp, ldb, sz, m, kl, ku, α, β, j); j += 1
            end
        end
    end
    return y
end

function _gbmv!(tr::Bool, cj::Bool, m::Integer, n::Integer, kl::Integer, ku::Integer, α::Number, AB, x, incx::Integer, β::Number, y, incy::Integer)
    m = Int(m); n = Int(n); kl = Int(kl); ku = Int(ku)
    ylen = tr ? n : m
    cj &= !(eltype(AB) <: Real)          # conj is the identity on a real band: 'C' is 'T'
    if !cj && _l2_simd_ok(AB, x, y, incx, incy)
        αT = convert(eltype(AB), α); βT = convert(eltype(AB), β)
        if tr
            # α==0 ⇒ y := βy, AB and x unreferenced. The T kernel fuses β, so it is entered before any
            # α check — unlike the N arm below and the generic arm at the bottom, which both guard.
            if _exactzero(α)
                _scale_y!(ylen, βT, y, 1); return y
            end
            return _gbmv_t_simd!(m, n, kl, ku, αT, AB, x, βT, y)         # β fused (no pre-scale pass)
        else
            _scale_y!(ylen, βT, y, 1); _exactzero(α) && return y
            # β is already applied, so the threaded bands only ACCUMULATE and are write-disjoint in
            # `y`. Each `y[i]` keeps its whole column chain on one worker in the same ascending order
            # the unsplit sweep uses, so this is bit-identical at any worker count with no partial,
            # no fold and no route token — the arm choice reads `kl + ku + 1`, which a row split
            # cannot move.
            nw = _gbmvn_workers(m, n, kl, ku, eltype(AB))
            if nw > 1
                GC.@preserve AB x y _gbmvn_threaded!(
                    m, n, kl, ku, αT, pointer(AB), stride(AB, 2), _ptr(x), _ptr(y), nw
                )
                return y
            end
            return _gbmv_n_simd!(m, n, kl, ku, αT, AB, x, y)            # y pre-scaled, kernel accumulates
        end
    elseif !tr && !cj && _l2c_simd_ok(AB, x, y, incx, incy)              # complex non-trans → complex axpy band
        αT = convert(eltype(AB), α); βT = convert(eltype(AB), β)
        _scale_y!(ylen, βT, y, 1); _exactzero(α) && return y
        return _gbmv_n_cmplx_simd!(m, n, kl, ku, αT, AB, x, y)
    end
    _scale_y!(ylen, β, y, incy)
    _exactzero(α) && return y
    sx = _start(tr ? m : n, incx); sy = _start(ylen, incy); s0 = zero(_et(AB)) * zero(_et(x))
    @inbounds for j in 1:n
        ilo = max(1, j - ku); ihi = min(m, j + kl)
        if !tr
            tmp = α * _ld(x, sx + (j - 1) * incx)
            for i in ilo:ihi
                aij = AB[ku + 1 + i - j, j]
                _st!(y, sy + (i - 1) * incy, _ld(y, sy + (i - 1) * incy) + tmp * aij)
            end
        else
            s = s0
            for i in ilo:ihi
                aij = AB[ku + 1 + i - j, j]; aij = cj ? conj(aij) : aij
                s += aij * _ld(x, sx + (i - 1) * incx)
            end
            _st!(y, sy + (j - 1) * incy, _ld(y, sy + (j - 1) * incy) + α * s)
        end
    end
    return y
end

# ── sbmv: y := α·A·x + β·y, A symmetric banded (k diagonals on `up` side) ───────────────────────
# Two-lane vectors: sbmv takes its columns in pairs through the fused panels of the packed product
# (`_spmv_upanel!`, `_spmv_lpanel!`), which load and store each y vector once for both columns. The
# two columns of a pair share all their rows but one: the first column of an upper pair reaches one
# row higher, the second column of a lower pair one row lower, and that element is applied here.
# Apple, k = 16, upper, time of one column at a time with one dot accumulator over time of this
# route at order 50 | 128 | 512 | 2048: 1.25 | 1.25 | 1.28 | 1.17.
# Takes the pairs at columns jb+1, jb+3, … that end at or before `jend`; returns the last column done.
@inline function _sbmv_pairs!(up::Bool, n::Int, k::Int, α::T, AB, x, y, jb::Int = 0, jend::Int = n) where {T <: BlasReal}
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y); ldb = stride(AB, 2); sz = sizeof(T)
        @inbounds while jb + 2 <= jend
            if up
                r0 = max(1, jb + 2 - k); e = zero(T)          # rows r0:jb+2 are in both columns
                if jb + 1 - k >= 1
                    h = jb + 1 - k; a = unsafe_load(Ap + jb * ldb * sz)          # A[h, jb+1] = AB[1, jb+1]
                    _stc!(y, yp, h, muladd(α * unsafe_load(xp, jb + 1), a, unsafe_load(yp, h)))
                    e = a * unsafe_load(xp, h)
                end
                bc = (
                    Ap + ((k + r0 - (jb + 1)) + jb * ldb) * sz,
                    Ap + ((k + r0 - (jb + 2)) + (jb + 1) * ldb) * sz,
                )
                _spmv_upanel!(jb + 3 - r0, α, bc, xp + (r0 - 1) * sz, yp + (r0 - 1) * sz, _carrier(y), _cbase(r0 - 1), Val(_SYMV_MR), Val(min(_SYMV_NB, _vwidth(T))))
                _stc!(y, yp, jb + 1, muladd(α, e, unsafe_load(yp, jb + 1)))
            else
                e1 = min(n, jb + 1 + k); e = zero(T)          # rows jb+1:e1 are in both columns
                bc = (Ap + jb * ldb * sz, Ap + ((jb + 1) * ldb - 1) * sz)
                _spmv_lpanel!(e1 - jb, α, bc, xp + jb * sz, yp + jb * sz, _carrier(y), _cbase(jb), Val(_SYMV_MR), Val(min(_SYMV_NB, _vwidth(T))))
                if jb + 2 + k <= n
                    t = jb + 2 + k; a = unsafe_load(Ap + (k + (jb + 1) * ldb) * sz)  # A[t, jb+2] = AB[k+1, jb+2]
                    _stc!(y, yp, t, muladd(α * unsafe_load(xp, jb + 2), a, unsafe_load(yp, t)))
                    e = a * unsafe_load(xp, t)
                    _stc!(y, yp, jb + 2, muladd(α, e, unsafe_load(yp, jb + 2)))
                end
            end
            jb += 2
        end
    end
    return jb
end
const _SBMV_PAIRS = _vwidth(Float64) == 2   # req8-ok: measured at two lanes only, table above

# sbmv window kernel: the window of `_gbmv_win_pass!` for a band stored as one triangle. The W
# columns of a pass add their stored elements, the diagonal included, to the rows they reach, which
# are the slots in registers. The other triangle of a column is the dot product of its elements off
# the diagonal with x over the same rows, so it takes no second load; it goes to the column's own
# row, which is in the window too. Each dot product runs on two accumulators. A column does not
# reach every lane of its first and last slot: for the update such a lane keeps its value, for the
# dot product it is zero in both factors.
# Apple (two lanes), Float64, upper, time of `_sbmv_pairs!` alone over time of this route: k = 16 at
# order 34 | 50 | 128 | 1000 | 2048: 1.4 | 1.6 | 2.2 | 2.4 | 2.3; order 1000 at k = 2 | 8 | 24 | 32 |
# 46: 2.8 | 2.8 | 1.9 | 1.7 | 1.15. Not measured at wider vectors, hence the literal.
# PDM: Literal — on where a Float64 vector has two lanes; measured on one Apple part, table above. It acts on two-lane element types only. | tune: candidate
const _SBMV_WIN = @load_preference("sbmv_win", _vwidth(Float64) == 2)::Bool

# Largest k of the window kernel: the slots, a broadcast and two dot accumulators per column of a
# pass, and the loaded vectors of A and x must fit the vector registers, NV + 3W + 2 <= _NVREG.
# PDM: Derived — formula over `_NVREG` and `_vwidth`.
@inline _sbmv_win_kmax(::Type{T}) where {T} = (W = _vwidth(T); W * (_NVREG - 3W - 2) - W)

# Passes at columns j, j+W, … <= jlast. The window starts at row j-K (upper) or j (lower) and holds
# W*NV rows; the caller guarantees that they exist in x and y and that j + 2W - 2 <= n.
@generated function _sbmv_win_pass!(
        yp::Ptr{T}, Ap::Ptr{T}, xp::Ptr{T}, α::T, ldb::Int, j::Int, jlast::Int, ::Val{K}, ::Val{UP}
    ) where {T <: BlasReal, K, UP}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); B = K + 1; NV = cld(B + W - 1, W)
    acc = [Symbol(:acc, s) for s in 0:(NV - 1)]
    pass = Expr(:block)
    for c in 0:(W - 1)
        push!(pass.args, :($(Symbol(:v, c)) = $V(α * unsafe_load(xp, j + $c))))
        push!(pass.args, :($(Symbol(:d, c, :_0)) = zero($V)), :($(Symbol(:d, c, :_1)) = zero($V)))
    end
    push!(pass.args, :($(acc[NV]) = vload($V, q + $((NV - 1) * W * sz))))
    for c in 0:(W - 1), s in 0:(NV - 1)
        off(l) = W * s + (l - 1) - c                               # row of the band column, 0-based
        cov = ntuple(l -> 0 <= off(l) <= K, W)                     # stored elements
        dcv = ntuple(l -> cov[l] && off(l) != (UP ? K : 0), W)     # … off the diagonal
        any(cov) || continue
        push!(pass.args, :(a = vload($V, cp + $((W * s - c) * sz) + $c * cs)))
        t = :(muladd($(Symbol(:v, c)), a, $(acc[s + 1])))
        if !all(cov)
            t = :(shufflevector($(acc[s + 1]), $t, Val($(ntuple(l -> cov[l] ? W + l - 1 : l - 1, W)))))
        end
        if any(dcv)
            d = Symbol(:d, c, :_, s % 2)
            xs = :(vload($V, xq + $(s * W * sz)))
            if all(dcv)
                push!(pass.args, :($d = muladd(a, $xs, $d)))
            else
                m = Val(ntuple(l -> dcv[l] ? l - 1 : W + l - 1, W))
                push!(pass.args, :($d = muladd(shufflevector(a, zero($V), $m), shufflevector($xs, zero($V), $m), $d)))
            end
        end
        push!(pass.args, :($(acc[s + 1]) = $t))
    end
    for c in 0:(W - 1)
        o = UP ? c + K : c; a = acc[o ÷ W + 1]; l = o % W + 1
        push!(pass.args, :($a = Base.setindex($a, muladd(α, sum($(Symbol(:d, c, :_0)) + $(Symbol(:d, c, :_1))), $a[$l]), $l)))
    end
    push!(pass.args, :(vstore($(acc[1]), q)))
    append!(pass.args, [:($(acc[s]) = $(acc[s + 1])) for s in 1:(NV - 1)])
    return quote
        top = $(UP ? :(j - $K) : :j)
        q = yp + (top - 1) * $sz; xq = xp + (top - 1) * $sz; cs = ldb * $sz; cp = Ap + (j - 1) * cs
        $([:($(acc[s + 1]) = vload($V, q + $(s * W * sz))) for s in 0:(NV - 2)]...)
        while j <= jlast
            $pass
            j += $W; q += $(W * sz); xq += $(W * sz); cp += $W * cs
        end
        $([:(vstore($(acc[s + 1]), q + $(s * W * sz))) for s in 0:(NV - 2)]...)
        return j
    end
end

# The kernel is compiled per k and triangle: one comparison chain over k.
@generated function _sbmv_win_sel!(
        yp::Ptr{T}, Ap::Ptr{T}, xp::Ptr{T}, α::T, ldb::Int, j::Int, jlast::Int, k::Int, up::Val{UP}
    ) where {T <: BlasReal, UP}
    ex = :(j)
    for K in _sbmv_win_kmax(T):-1:1
        ex = :(k == $K ? _sbmv_win_pass!(yp, Ap, xp, α, ldb, j, jlast, Val($K), up) : $ex)
    end
    return ex
end

# Runs the passes from column j0 on, as far as the window stays inside the matrix; returns the last
# column done (j0 - 1 when no pass fits).
@inline function _sbmv_win!(up::Bool, n::Int, k::Int, α::T, AB, x, y, j0::Int) where {T <: BlasReal}
    W = _vwidth(T); rows = W * cld(k + W, W)
    jmax = min(n - 2W + 2, n - rows + 1 + (up ? k : 0))
    (j0 <= jmax && (!up || j0 > k)) || return j0 - 1
    jlast = j0 + ((jmax - j0) ÷ W) * W; top = up ? j0 - k : j0
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y); ldb = stride(AB, 2)
        _seg(y, yp, top - 1, jlast - j0 + rows); _seg(x, xp, top - 1, jlast - j0 + rows)   # extents of all passes
        _seg(AB, Ap, (j0 - 1) * ldb, (jlast + W - 1 - j0) * ldb + k + W)
        j = up ? _sbmv_win_sel!(yp, Ap, xp, α, ldb, j0, jlast, k, Val(true)) :
            _sbmv_win_sel!(yp, Ap, xp, α, ldb, j0, jlast, k, Val(false))
    end
    return j - 1
end

@inline function _sbmv_simd!(up::Bool, n::Int, k::Int, α::T, AB, x, y) where {T <: BlasReal}
    j0 = 0
    if _SBMV_PAIRS && _vwidth(T) == 2 && k >= 2
        if _SBMV_WIN && k <= _sbmv_win_kmax(T)
            # an upper window starts below row k: the columns before it go in pairs
            up && (j0 = _sbmv_pairs!(up, n, k, α, AB, x, y, 0, min(n, k + k % 2)))
            j0 = _sbmv_win!(up, n, k, α, AB, x, y, j0 + 1)
        end
        j0 = _sbmv_pairs!(up, n, k, α, AB, x, y, j0)
    end
    GC.@preserve AB x y begin
        Ap = pointer(AB); xp = _ptr(x); yp = _ptr(y); ldb = stride(AB, 2); sz = sizeof(T)
        @inbounds for j in (j0 + 1):n
            axj = α * unsafe_load(xp, j)
            if up                                       # band A[max(1,j-k):j, j]; diag AB[k+1,j]
                ilo = max(1, j - k); len = j - ilo
                ajj = unsafe_load(Ap + (k + (j - 1) * ldb) * sz)
                segp = _seg(AB, Ap, (k + ilo - j) + (j - 1) * ldb, len)  # AB[k+1+ilo-j, j]
                s = _symv_col!(len, axj, segp, _seg(x, xp, ilo - 1, len), _seg(y, yp, ilo - 1, len))
            else                                        # band A[j:min(n,j+k), j]; diag AB[1,j]
                ihi = min(n, j + k); len = ihi - j
                ajj = unsafe_load(Ap + (j - 1) * ldb * sz)
                segp = _seg(AB, Ap, 1 + (j - 1) * ldb, len)            # AB[2, j]
                s = _symv_col!(len, axj, segp, _seg(x, xp, j, len), _seg(y, yp, j, len))
            end
            _stc!(y, yp, j, unsafe_load(yp, j) + axj * ajj + α * s)
        end
    end
    return y
end

# Complex Hermitian banded mv: the banded analog of _hemv_cmplx! — per column, run the fused two-sided
# _hemv_col_cmplx! over the (contiguous) band segment, then add the real-diagonal + conj-dot term. β·y
# pre-scaled by the driver. `up`: band above diag stored AB[k+1+i-j,j], diag AB[k+1,j]; `lo`: mirror.
@inline function _hbmv_cmplx_simd!(up::Bool, n::Int, k::Int, α::T, AB, x, y) where {T <: BlasComplex}
    Tr = real(T)
    GC.@preserve AB x y begin
        Ap = Ptr{Tr}(pointer(AB)); xp = Ptr{Tr}(_ptr(x)); yp = Ptr{Tr}(_ptr(y))
        Apc = pointer(AB); xpc = _ptr(x); ypc = _ptr(y)     # Ptr{Complex}
        ldb = stride(AB, 2); szr = sizeof(Tr)
        @inbounds for j in 1:n
            tmp = α * unsafe_load(xpc, j); sr = zero(Tr); si = zero(Tr)
            if up
                ilo = max(1, j - k); L = j - ilo
                if L > 0
                    off = (k + ilo - j + (j - 1) * ldb) * 2; seg = (ilo - 1) * 2        # AB[k+1+ilo-j,j]; x/y[ilo]
                    sr, si = _hemv_col_cmplx!(L, real(tmp), imag(tmp), Ap + off * szr, xp + seg * szr, yp + seg * szr)
                end
                ajj = unsafe_load(Ap, (k + (j - 1) * ldb) * 2 + 1)                       # real(AB[k+1,j])
            else
                ihi = min(n, j + k); L = ihi - j
                if L > 0
                    off = (1 + (j - 1) * ldb) * 2; seg = j * 2                           # AB[2,j]; x/y[j+1]
                    sr, si = _hemv_col_cmplx!(L, real(tmp), imag(tmp), Ap + off * szr, xp + seg * szr, yp + seg * szr)
                end
                ajj = unsafe_load(Ap, ((j - 1) * ldb) * 2 + 1)                           # real(AB[1,j])
            end
            # `ypc` is the COMPLEX view of y (the kernel also holds a real-typed `yp` for the SIMD
            # segments). Check against `y` itself, whose element type matches `ypc` — index j is in
            # complex elements, so the carrier and the index agree.
            _stc!(y, ypc, j, unsafe_load(ypc, j) + tmp * ajj + α * Complex{Tr}(sr, si))
        end
    end
    return y
end

# Generic symmetric/Hermitian banded (herm=true ⇒ conj + real diagonal). Covers sbmv complex & hbmv.
function _sbmv_generic!(up::Bool, herm::Bool, n::Int, k::Int, α::Number, AB, x, incx::Integer, β::Number, y, incy::Integer)
    _scale_y!(n, β, y, incy)
    _exactzero(α) && return y
    sx = _start(n, incx); sy = _start(n, incy); s0 = zero(_et(AB)) * zero(_et(x))
    @inbounds for j in 1:n
        tmp = α * _ld(x, sx + (j - 1) * incx); s = s0
        rng = up ? (max(1, j - k):(j - 1)) : ((j + 1):min(n, j + k))
        for i in rng
            aij = up ? AB[k + 1 + i - j, j] : AB[1 + i - j, j]
            _st!(y, sy + (i - 1) * incy, _ld(y, sy + (i - 1) * incy) + tmp * aij)
            s += (herm ? conj(aij) : aij) * _ld(x, sx + (i - 1) * incx)
        end
        ajj = up ? AB[k + 1, j] : AB[1, j]
        _st!(y, sy + (j - 1) * incy, _ld(y, sy + (j - 1) * incy) + tmp * (herm ? real(ajj) : ajj) + α * s)
    end
    return y
end

function _sbmv!(up::Bool, n::Integer, k::Integer, α::Number, AB, x, incx::Integer, β::Number, y, incy::Integer)
    n = Int(n); k = Int(k)
    if _l2_simd_ok(AB, x, y, incx, incy)
        _scale_y!(n, β, y, incy)
        _exactzero(α) && return y
        return _sbmv_simd!(up, n, k, convert(eltype(AB), α), AB, x, y)
    end
    return _sbmv_generic!(up, false, n, k, α, AB, x, incx, β, y, incy)
end
function _hbmv!(up, n, k, α, AB, x, incx, β, y, incy)
    if _l2c_simd_ok(AB, x, y, incx, incy)                        # complex contiguous → fused hemv-col band kernel
        _scale_y!(Int(n), convert(eltype(AB), β), y, 1); _exactzero(α) && return y
        return _hbmv_cmplx_simd!(up, Int(n), Int(k), convert(eltype(AB), α), AB, x, y)
    end
    return _sbmv_generic!(up, true, Int(n), Int(k), α, AB, x, incx, β, y, incy)
end

# ── tbmv / tbsv: x := op(A)·x  /  op(A)⁻¹·x, A triangular banded ────────────────────────────────
# Band-segment helpers per column j (returns 0-based AB-row offset of the segment start + length of
# the strictly off-diagonal part + 0-based offset of the diagonal element within the column).
@inline function _tb_simd!(solve::Bool, up::Bool, tr::Bool, unit::Bool, n::Int, k::Int, AB, x)
    T = eltype(AB)
    GC.@preserve AB x begin
        Ap = pointer(AB); xp = _ptr(x); ldb = stride(AB, 2); sz = sizeof(T)
        # column j: up ⇒ off-diag A[ilo:j-1,j] at AB[k+1+ilo-j,j], diag AB[k+1,j];
        #           !up ⇒ off-diag A[j+1:ihi,j] at AB[2,j],         diag AB[1,j]
        cofs(j) = up ? (max(1, j - k), Ap + ((k + max(1, j - k) - j) + (j - 1) * ldb) * sz, j - max(1, j - k), Ap + (k + (j - 1) * ldb) * sz, xp + (max(1, j - k) - 1) * sz) :
            (j, Ap + (1 + (j - 1) * ldb) * sz, min(n, j + k) - j, Ap + (j - 1) * ldb * sz, xp + j * sz)
        if !tr                                          # multiply/solve N
            order = (up != solve) ? (1:n) : (n:-1:1)    # trmv: U→asc,L→desc ; trsv: U→desc,L→asc
            @inbounds for j in order
                _, segp, len, dgp, xseg = cofs(j)
                if solve
                    unit || _stc!(x, xp, j, unsafe_load(xp, j) / unsafe_load(dgp))
                    _axpy_simd!(len, -unsafe_load(xp, j), segp, xseg)
                else
                    t = unsafe_load(xp, j)
                    _axpy_simd!(len, t, segp, xseg)
                    unit || _stc!(x, xp, j, t * unsafe_load(dgp))
                end
            end
        else                                            # transpose: dot form
            order = (up != solve) ? (n:-1:1) : (1:n)
            @inbounds for j in order
                _, segp, len, dgp, xseg = cofs(j)
                if solve
                    t = unsafe_load(xp, j) - _dot_simd(len, segp, xseg, T)
                    unit || (t /= unsafe_load(dgp))
                    _stc!(x, xp, j, t)
                else
                    xj = unsafe_load(xp, j)
                    s = _dot_simd(len, segp, xseg, T)
                    _stc!(x, xp, j, (unit ? xj : xj * unsafe_load(dgp)) + s)
                end
            end
        end
    end
    return x
end

function _tb_generic!(solve::Bool, up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Int, k::Int, AB, x, incx::Integer)
    sx = _start(n, incx)
    abij = (i, j) -> (v = up ? AB[k + 1 + i - j, j] : AB[1 + i - j, j]; cj ? conj(v) : v)
    abjj = (j) -> (v = up ? AB[k + 1, j] : AB[1, j]; cj ? conj(v) : v)
    rng(j) = up ? (max(1, j - k):(j - 1)) : ((j + 1):min(n, j + k))
    if !tr
        order = (up != solve) ? (1:n) : (n:-1:1)
        @inbounds for j in order
            if solve
                unit || _st!(x, sx + (j - 1) * incx, _ld(x, sx + (j - 1) * incx) / abjj(j))
                xj = _ld(x, sx + (j - 1) * incx)
                for i in rng(j)
                    _st!(x, sx + (i - 1) * incx, _ld(x, sx + (i - 1) * incx) - xj * abij(i, j))
                end
            else
                xj = _ld(x, sx + (j - 1) * incx)
                for i in rng(j)
                    _st!(x, sx + (i - 1) * incx, _ld(x, sx + (i - 1) * incx) + xj * abij(i, j))
                end
                unit || _st!(x, sx + (j - 1) * incx, xj * abjj(j))
            end
        end
    else
        order = (up != solve) ? (n:-1:1) : (1:n)
        @inbounds for j in order
            s = _ld(x, sx + (j - 1) * incx)
            if solve
                for i in rng(j)
                    s -= abij(i, j) * _ld(x, sx + (i - 1) * incx)
                end
                unit || (s /= abjj(j))
                _st!(x, sx + (j - 1) * incx, s)
            else
                s = unit ? s : s * abjj(j)
                for i in rng(j)
                    s += abij(i, j) * _ld(x, sx + (i - 1) * incx)
                end
                _st!(x, sx + (j - 1) * incx, s)
            end
        end
    end
    return x
end

# `_l2v_simd_ok` admits real element types only, where conj is the identity: `cj` does not gate it.
function _tbmv!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Integer, k::Integer, AB, x, incx::Integer)
    if _l2v_simd_ok(AB, x, incx)
        return _tb_simd!(false, up, tr, unit, Int(n), Int(k), AB, x)
    end
    return _tb_generic!(false, up, tr, cj, unit, Int(n), Int(k), AB, x, incx)
end
function _tbsv!(up::Bool, tr::Bool, cj::Bool, unit::Bool, n::Integer, k::Integer, AB, x, incx::Integer)
    if _l2v_simd_ok(AB, x, incx)
        return _tb_simd!(true, up, tr, unit, Int(n), Int(k), AB, x)
    end
    return _tb_generic!(true, up, tr, cj, unit, Int(n), Int(k), AB, x, incx)
end
