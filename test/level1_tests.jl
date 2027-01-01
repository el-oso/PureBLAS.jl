@testmodule Oracle begin
    using LinearAlgebra
    import LinearAlgebra.BLAS as B
    export relerr, tol, B, TYPES, SIZES
    relerr(a, b) = norm(a .- b) / max(norm(b), eps(Float64))
    tol(::Type{T}) where {T} = T <: Union{Float32, ComplexF32} ? 1.0e-3 : 1.0e-10
    const TYPES = (Float32, Float64, ComplexF32, ComplexF64)
    const SIZES = (1, 2, 7, 8, 9, 16, 31, 1000)
end

@testitem "Level-1 contiguous vs OpenBLAS" setup = [Oracle] begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    @testset "$T n=$n" for T in TYPES, n in SIZES
        x = randn(T, n); y = randn(T, n); a = randn(T)
        # axpy! (native API)
        yb = copy(y); B.axpy!(a, x, yb)
        yp = copy(y); PureBLAS.axpy!(yp, a, x)
        @test relerr(yp, yb) < tol(T)
        # scal!
        xb = copy(x); B.scal!(a, xb)
        xp = copy(x); PureBLAS.scal!(a, xp)
        @test relerr(xp, xb) < tol(T)
        # blascopy!
        yp = similar(y); PureBLAS.blascopy!(yp, x)
        @test yp == x
        # swap!
        xp = copy(x); yp = copy(y); PureBLAS.swap!(xp, yp)
        @test xp == y && yp == x
        # dot (conjugated, matches LinearAlgebra.dot) and dotu (unconjugated)
        @test relerr(PureBLAS.dot(x, y), dot(x, y)) < tol(T)
        duref = T <: Complex ? B.dotu(x, y) : dot(x, y)
        @test relerr(PureBLAS.dotu(x, y), duref) < tol(T)
        # nrm2 / asum / iamax
        @test relerr(PureBLAS.nrm2(x), B.nrm2(x)) < tol(T)
        @test relerr(PureBLAS.asum(x), B.asum(x)) < tol(T)
        @test PureBLAS.iamax(x) == B.iamax(x)
    end
end

@testitem "Level-1 empty (n=0) edge cases" begin
    using PureBLAS
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        x = T[]; y = T[]
        @test PureBLAS.axpy!(copy(y), one(T), x) == y     # no-op
        @test PureBLAS.nrm2(x) == 0
        @test PureBLAS.asum(x) == 0
        @test PureBLAS.iamax(x) == 0
        @test PureBLAS.dot(x, y) == 0
    end
end

# Two-vector ops (axpy, dot, dotu) support negative/mismatched increments per the BLAS spec.
@testitem "nrm2 overflow/underflow safety vs OpenBLAS" setup = [Oracle] begin
    using PureBLAS
    import LinearAlgebra.BLAS as B
    @testset "$T" for T in (Float32, Float64)
        big = T <: Float32 ? T(1.0f30) : T(1.0e200)    # naive Σx² overflows to Inf
        tiny = T <: Float32 ? T(1.0f-30) : T(1.0e-200)  # naive Σx² underflows to 0
        for v in (big, tiny)
            x = fill(v, 100)
            @test PureBLAS.nrm2(x) ≈ B.nrm2(x) rtol = tol(T)
            @test isfinite(PureBLAS.nrm2(x)) && PureBLAS.nrm2(x) > 0
        end
    end
end

@testitem "nrm2: subnormal squares and several Infs vs OpenBLAS" begin
    using PureBLAS
    import LinearAlgebra.BLAS as B
    # Squares in the subnormal range are finite and nonzero but lose bits; two Infs must not make Inf/Inf.
    # The reference `nrm2` returns NaN when an element holds a NaN, and otherwise Inf when one holds an
    # Inf. Those two results are stated here and not read from the installed library, whose kernels
    # differ by architecture on a vector that holds an Inf.
    @testset "$T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        R = real(T); s = R === Float32 ? R(1.0f-20) : R(1.0e-160)
        small = (fill(T(s), 16), fill(T(s), 3000), T.(s .* (1:40)))
        special = (T[Inf, Inf], T[-Inf, Inf, 2], T[Inf, 1], T[Inf, NaN], T[NaN, Inf], T[NaN, 1])
        special = T <: Complex ? (special..., T[complex(R(Inf), R(Inf))], T[complex(R(1), R(-Inf)), R(Inf)]) : special
        for x in (small..., special...), v in (x, view(repeat(x; inner = 2), 1:2:(2length(x))))
            pb = PureBLAS.nrm2(v); ob = B.nrm2(collect(v))
            if any(isnan, v)
                @test isnan(pb)
            elseif any(isinf, v)
                @test pb == R(Inf)
            else
                @test isfinite(ob) && isapprox(pb, ob; rtol = 8eps(R))
            end
        end
    end
end

@testitem "Level-1 strided two-vector vs OpenBLAS" setup = [Oracle] begin
    using PureBLAS
    import LinearAlgebra.BLAS as B
    P = PureBLAS
    @testset "$T inc=($ix,$iy)" for T in TYPES,
            (ix, iy) in ((2, 1), (1, 3), (2, 3), (-1, 1), (-2, -3))

        n = 50
        lenx = 1 + (n - 1) * abs(ix); leny = 1 + (n - 1) * abs(iy)
        x = randn(T, lenx); y = randn(T, leny); a = randn(T)
        yb = copy(y); B.axpy!(n, a, x, ix, yb, iy)
        yp = copy(y); P._axpy!(n, a, x, ix, yp, iy)
        @test relerr(yp, yb) < tol(T)
        # OpenBLAS exposes ?dot for real, ?dotu/?dotc for complex.
        dref = T <: Complex ? B.dotu(n, x, ix, y, iy) : B.dot(n, x, ix, y, iy)
        @test relerr(P._dotu(n, x, ix, y, iy), dref) < tol(T)
        dcref = T <: Complex ? B.dotc(n, x, ix, y, iy) : B.dot(n, x, ix, y, iy)
        @test relerr(P._dotc(n, x, ix, y, iy), dcref) < tol(T)
    end
end

# Single-vector ops (scal, nrm2, asum, iamax) are spec'd for incx ≥ 1 (reference BLAS returns 0
# for incx < 1); test against OpenBLAS with positive strides only.
@testitem "Level-1 strided single-vector vs OpenBLAS" setup = [Oracle] begin
    using PureBLAS
    import LinearAlgebra.BLAS as B
    P = PureBLAS
    @testset "$T inc=$ix" for T in TYPES, ix in (1, 2, 3)
        n = 50; lenx = 1 + (n - 1) * ix
        x = randn(T, lenx); a = randn(T)
        @test relerr(P._nrm2(n, x, ix), B.nrm2(n, x, ix)) < tol(T)
        @test relerr(P._asum(n, x, ix), B.asum(n, x, ix)) < tol(T)
        @test P._iamax(n, x, ix) == B.iamax(n, x, ix)
        xb = copy(x); B.scal!(n, a, xb, ix)
        xp = copy(x); P._scal!(n, a, xp, ix)
        @test relerr(xp, xb) < tol(T)
    end
end

# iamax with NaN/Inf had NO coverage before 2026-07-31, which is why two proposed optimisations of
# `_iamax_thresh4!` had to be rejected on review rather than caught by a test: a value max-tree in the
# hot path lets a NaN lane HIDE a real maximum in the same lane of another block, and the cold path's
# `maximum(::Vec)` resolves to `fmax` or `fmaximum` depending on SIMD.jl's SUPPORTS_FMAXIMUM_FMINIMUM,
# so its NaN semantics are not even stable across dependency versions.
#
# The oracle is reference netlib `idamax` transcribed directly (init to |x[1]|, sequential strict `>`),
# NOT `BLAS.iamax`: OpenBLAS's vectorised kernel DISAGREES with netlib on NaN — for [1.0, NaN, 2.0] it
# returns 2 (picks the NaN) where netlib and PureBLAS return 3 (NaN fails `>`, so it is skipped).
# Pinning against OpenBLAS here would therefore encode a bug and forbid the correct behaviour.
# Note the asymmetry this exposes and deliberately preserves: a NaN at position 1 poisons the whole
# scan (result 1, because DMAX starts as NaN and nothing compares greater), while a NaN anywhere else
# is simply skipped. That is reference behaviour, not an accident.
@testitem "iamax NaN/Inf semantics (netlib reference oracle)" begin
    using PureBLAS

    function ref_iamax(x)                      # netlib idamax, verbatim
        n = length(x)
        n < 1 && return 0
        n == 1 && return 1
        dmax = abs(x[1]); ix = 1
        for k in 2:n
            if abs(x[k]) > dmax
                dmax = abs(x[k]); ix = k
            end
        end
        ix
    end

    for T in (Float32, Float64)
        nan, inf = T(NaN), T(Inf)
        cases = Vector{T}[
            T[nan, 1, 2], T[1, nan, 2], T[1, 2, nan], T[nan, nan, nan],
            T[nan, 1, 9, 3], T[1, inf, 2], T[1, -inf, 2], T[inf, nan, 1],
            T[nan, inf, 1], T[3, -3, 3],
            # NaN placed in each SIMD lane/block position, with the true max after it
            vcat(fill(T(1), 8), T[nan], fill(T(2), 8), T[9]),
            vcat(fill(T(1), 31), T[nan], fill(T(2), 31), T[9]),
            vcat(fill(T(1), 64), T[nan], fill(T(2), 64), T[9]),
            vcat(T[nan], fill(T(1), 128), T[9]),               # NaN first, long ⇒ SIMD path
            vcat(fill(T(1), 100), T[inf], fill(T(2), 100)),
            vcat(fill(T(1), 100), T[nan], fill(T(2), 100), T[inf]),
        ]
        for x in cases
            @test PureBLAS.iamax(x) == ref_iamax(x)
        end
        # every single-NaN position in a vector long enough to exercise all three kernel tiers
        for pos in (1, 2, 8, 9, 17, 33, 64, 65, 100, 127, 128)
            x = collect(T, 1:128); x[pos] = nan
            @test PureBLAS.iamax(x) == ref_iamax(x)
        end
        # NaN AND the true max in the same lane of different blocks — the case a max-tree would break
        for W in (4, 8), blk in (1, 2, 3)
            x = fill(T(1), 4W); x[W ÷ 2] = nan; x[blk * W + W ÷ 2] = T(99)
            @test PureBLAS.iamax(x) == ref_iamax(x)
        end
        # NaN immediately followed by the UNIQUE global max, at every alignment. This is the case that
        # discriminates a block-local rescan seed from netlib's running-max walk: if the rescan seeds its
        # block max from lane 1 and that lane is the NaN, the block is silently dropped and the true max
        # is never seen. The `collect(1:128)` sweep above cannot catch it — there a LATER block always
        # holds a bigger element, so the answer comes out right despite the dropped block. Sweeping every
        # p covers lane 1 of every block for every vector width. Regression for the 2026-08-01 fix.
        for p in 1:127
            x = fill(T(1), 128); x[p] = nan; x[p + 1] = T(99)
            @test PureBLAS.iamax(x) == ref_iamax(x)
        end
    end
end

# FIRST-OCCURRENCE (tie) semantics — the companion hazard to the NaN item above, and the one a
# BLIS-style restructure would break. `bli_damaxv_zen_int_avx512` finds the maximum VALUE with a
# vmaxpd merge tree, records only which BLOCK won, and recovers the index at the end by a scalar
# equality-rescan of that block. If the same magnitude also occurs in an EARLIER block, that shape
# returns the later index; netlib idamax returns the FIRST (its update is a strict `>`, so an equal
# element never displaces the incumbent). The existing cases above are almost all UNIQUE-max vectors,
# so they cannot see this: `T[3, -3, 3]` is the only tie, and it is 3 elements long — below every
# SIMD tier. These sweep ties across lanes, across blocks, and at every alignment.
#
# Also pinned here: |−0.0| == |0.0| is a tie (must give index 1, not 2), and ±x are a tie under abs.
@testitem "iamax first-occurrence on ties (netlib reference oracle)" begin
    using PureBLAS

    function ref_iamax(x)                      # netlib idamax, verbatim — strict `>`, so ties keep first
        n = length(x)
        n < 1 && return 0
        n == 1 && return 1
        dmax = abs(x[1]); ix = 1
        for k in 2:n
            if abs(x[k]) > dmax
                dmax = abs(x[k]); ix = k
            end
        end
        ix
    end

    for T in (Float32, Float64)
        nan = T(NaN)
        cases = Vector{T}[
            T[0, -0.0], T[-0.0, 0], T[5, -5], T[-5, 5],          # sign/zero ties
            fill(T(7), 3), fill(T(7), 8), fill(T(7), 64), fill(T(7), 300),   # all-equal, every tier
        ]
        for x in cases
            @test PureBLAS.iamax(x) == ref_iamax(x)
        end
        # the SAME maximum magnitude in two different blocks: the first must win. Sweep both positions
        # across lane and block boundaries for both vector widths.
        for n in (64, 128, 300), p in (1, 2, 4, 8, 9, 16, 17, 32, 33, 63, 64)
            p < n || continue
            for q in (p + 1, p + 8, p + 16, p + 63)
                q <= n || continue
                x = fill(T(1), n); x[p] = T(99); x[q] = T(99)     # exact tie, p < q ⇒ answer is p
                @test PureBLAS.iamax(x) == ref_iamax(x) == p
                x2 = fill(T(1), n); x2[p] = T(99); x2[q] = T(-99) # tie under abs
                @test PureBLAS.iamax(x2) == ref_iamax(x2) == p
            end
        end
        # a tie whose duplicate sits in a LATER block than a NaN — combines both hazards
        for p in (2, 9, 17, 65)
            x = fill(T(1), 128); x[p] = nan; x[p + 1] = T(50); x[p + 40] = T(50)
            @test PureBLAS.iamax(x) == ref_iamax(x)
        end
    end
end

# SAME-LANE, CROSS-BLOCK NaN/max pairs — the input class that breaks a max-TREE detect, which is what
# `_iamax_thresh4!` uses below L2. The tree computes m = vmax(vmax(v0,v1), vmax(v2,v3)) over the four
# blocks of one iteration and then asks whether any lane of m exceeds the running threshold. vmaxpd
# PROPAGATES a NaN over a real maximum in the same lane of another block, so an ORDERED compare
# (`any(m > thr)`) would swallow the real max and skip the whole iteration. The shipped detect uses the
# UNORDERED form (`any(!(m <= thr))`), under which a NaN lane conservatively fires the cold path and the
# byte-for-byte-unchanged gmax-seeded walk then resolves the true answer.
#
# These pin that. Every pair is placed at the SAME lane of two different blocks within ONE 4W iteration,
# in both orders and at all three tree levels (blocks 0-1, 0-2, 0-3), for both vector widths. Also the
# leftover-W and scalar-tail regions, the n = 4W routing threshold, and ties across blocks.
@testitem "iamax max-tree detect: same-lane cross-block NaN/max (netlib reference oracle)" begin
    using PureBLAS

    function ref_iamax(x)
        n = length(x)
        n < 1 && return 0
        n == 1 && return 1
        dmax = abs(x[1]); ix = 1
        for k in 2:n
            if abs(x[k]) > dmax
                dmax = abs(x[k]); ix = k
            end
        end
        ix
    end

    for T in (Float32, Float64)
        nan, inf = T(NaN), T(Inf)
        for W in (4, 8, 16)                       # cover both real widths and F32's W=16
            n = 8W
            for l in 1:W, d in (W, 2W, 3W)        # same lane l, blocks 1 apart / 2 apart / 3 apart
                l + d <= n || continue
                x = ones(T, n); x[l] = nan; x[l + d] = T(99)       # NaN before the max
                @test PureBLAS.iamax(x) == ref_iamax(x)
                y = ones(T, n); y[l] = T(99); y[l + d] = nan       # max before the NaN
                @test PureBLAS.iamax(y) == ref_iamax(y)
            end
            # the true max in a DIFFERENT block of a NaN-poisoned iteration
            for l in (1, W ÷ 2, W)
                x = ones(T, n); x[l] = nan; x[l + W + 1] = T(55)
                @test PureBLAS.iamax(x) == ref_iamax(x)
            end
        end
        # NaN at position 1 on both sides of the n = 4W routing threshold, all-NaN, and the tail regions
        for n in (15, 16, 17, 31, 32, 33, 63, 64, 65, 100)
            x = collect(T, 1:n); x[1] = nan
            @test PureBLAS.iamax(x) == ref_iamax(x)
            y = fill(nan, n)
            @test PureBLAS.iamax(y) == ref_iamax(y)
            z = collect(T, 1:n); z[n] = nan                        # NaN in the scalar tail
            @test PureBLAS.iamax(z) == ref_iamax(z)
        end
        # NaN in the leftover-W region specifically (n just past a 4W multiple), and +-Inf with NaN
        for n in (36, 68, 132)
            x = ones(T, n); x[n - 2] = nan; x[n - 1] = T(9)
            @test PureBLAS.iamax(x) == ref_iamax(x)
            y = ones(T, n); y[3] = inf; y[n - 3] = nan; y[n - 1] = -inf
            @test PureBLAS.iamax(y) == ref_iamax(y)
        end
        # ties across blocks WITHIN one iteration, and across iterations — first must win either way
        let x = ones(T, 128)
            x[33] = T(7); x[41] = T(7)
            @test PureBLAS.iamax(x) == ref_iamax(x) == 33
        end
        let x = ones(T, 512)
            x[5] = T(7); x[300] = T(7)
            @test PureBLAS.iamax(x) == ref_iamax(x) == 5
        end
    end
end

# Every iamax kernel, called BY NAME — because dispatch decides which one a size reaches, and that is
# how a real bug shipped.
#
# The testitem above is named "max-tree detect" and builds exactly the same-lane cross-block NaN/max
# shape the tree kernel is vulnerable to — but it calls the PUBLIC `PureBLAS.iamax`, and all of its
# sizes (n = 8W <= 128 elements, <= 1 KB) are L1-resident, so `_iamax_simd!` routed every one of its
# assertions to `_iamax_thresh!`. It never once executed `_iamax_tree!`. Meanwhile the tree WAS live for
# `_L1_BYTES < n*sizeof(T) <= _L2_BYTES`, where its fold `vifelse(a > b, a, b)` let a NaN swallow a
# larger value and then be dropped itself one node up — so `PureBLAS.iamax` returned its seed index 1
# where netlib and OpenBLAS return 2 (n=4161, x[2]=99, x[10]=NaN). Found only by widening the dispatch
# during an unrelated perf experiment; nothing in the suite pointed at it.
#
# So: exercise each kernel directly, at sizes INSIDE and OUTSIDE its dispatched band. A residency
# threshold must never again be able to silently redirect a kernel's assertions elsewhere.
@testitem "iamax kernels by name: NaN/tie contract per kernel, independent of dispatch" begin
    using PureBLAS
    using PureBLAS: _iamax_tree!, _iamax_thresh!, _iamax_chain4!,
        _IAMAX_NB_TREE, _IAMAX_NB_RESIDENT, _IAMAX_NB_STREAM, _vwidth

    function ref_iamax(x)                                  # netlib idamax: strict >, so NaN never wins
        n = length(x)
        n < 1 && return 0
        dmax = abs(x[1]); ix = 1
        for k in 2:n
            abs(x[k]) > dmax && (dmax = abs(x[k]); ix = k)
        end
        return ix
    end

    for T in (Float32, Float64)
        W = _vwidth(T)
        nan, inf = T(NaN), T(Inf)
        # The tree and threshold kernels take the running-maximum SEED and report 0 for "nothing in
        # this range beat it". The netlib contract is seed-from-|x[1]| with 0 mapped back to 1, which
        # is what `_iamax_simd!` does — reproduce it here so each kernel is still measured against the
        # netlib oracle rather than against its own raw convention. `_iamax_chain4!` still seeds
        # internally and keeps the plain two-argument shape.
        nl(f) = (n, p) -> (v = f(n, p, abs(unsafe_load(p, 1))); iszero(v) ? 1 : v)
        kernels = (
            ("tree", nl((n, p, s) -> _iamax_tree!(Val(_IAMAX_NB_TREE), n, p, s))),
            ("thresh_resident", nl((n, p, s) -> _iamax_thresh!(Val(_IAMAX_NB_RESIDENT), n, p, s))),
            ("thresh_stream", nl((n, p, s) -> _iamax_thresh!(Val(_IAMAX_NB_STREAM), n, p, s))),
            ("chain4", (n, p) -> _iamax_chain4!(n, p)),
        )
        run(k, x) = GC.@preserve x k(length(x), pointer(x))

        for (_, k) in kernels
            # PRECONDITION: every one of these kernels requires n >= 4W and is called only under that
            # guard in production (`_iamax_simd_try` returns 0 below it so the scalar loop takes over).
            # `_iamax_chain4!` preloads four blocks unconditionally, so a smaller n reads past the end —
            # calling it below its contract tests nothing real. Sizes below start at 4W deliberately.
            # They span: exactly the 4W floor, one full unrolled step, several steps, and non-multiples
            # that land in the leftover-W loop and the scalar remainder.
            for n in (4W, 8W, 16W, 64W, 64W + W + 3, 513W ÷ 2)
                n >= 4W || continue
                # same-lane cross-block: the max at l, a NaN d lanes later with d a multiple of W.
                # BOTH directions — only max-then-NaN exposed the fold bug.
                for l in (1, 2, W ÷ 2, W), d in (W, 2W, 3W)
                    l + d <= n || continue
                    y = ones(T, n); y[l] = T(99); y[l + d] = nan
                    @test run(k, y) == ref_iamax(y)
                    x = ones(T, n); x[l] = nan; x[l + d] = T(99)
                    @test run(k, x) == ref_iamax(x)
                end
                # NaN-only, NaN at the seed, Inf mixed with NaN, and the scalar tail
                let a = fill(nan, n)
                    @test run(k, a) == ref_iamax(a)
                end
                let a = collect(T, 1:n)
                    a[1] = nan
                    @test run(k, a) == ref_iamax(a)
                end
                let a = ones(T, n)
                    a[max(1, n - 1)] = nan; a[n] = T(5)
                    @test run(k, a) == ref_iamax(a)
                end
                let a = ones(T, n)
                    a[2] = inf; a[min(n, 3)] = nan; a[n] = -inf
                    @test run(k, a) == ref_iamax(a)
                end
                # first-occurrence on ties, within and across unrolled steps
                let a = ones(T, n)
                    a[1 + (n ÷ 4)] = T(7); a[1 + (3n ÷ 4)] = T(7)
                    @test run(k, a) == ref_iamax(a)
                end
            end
        end
    end
end

# ── req#11 FOR LEVEL 1: bitwise reproducibility across thread counts ────────────────────────────────
#
# `dot`, `asum`, `nrm2`, `axpy!` and `scal!` partition `n` across workers. The three reductions hold
# the property by a FIXED-BLOCK grid: `n` is cut into `cld(n, _red_block(T))` blocks whose size does
# not depend on the worker count, each block is reduced by the serial kernel, and the partials are
# folded in index order. So a worker count changes which task computes a partial and nothing about how
# the partials combine. These items are what makes that claim checkable rather than asserted.
#
# THE LADDER IS DERIVED FROM THE BLOCK SIZE, not written as numbers. A literal ladder stops testing the
# boundaries the moment `_red_block` changes, and silently: every case would still pass, in the
# interior. `nblk ÷ 2` workers is the admission rule, so 4 blocks is the smallest n that threads at
# all, and `2 * nt` blocks is the smallest that reaches every worker.
@testitem "L1 real: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        # Compare BIT PATTERNS, never a tolerance: a 1e-16 divergence is a divergence.
        bits(v::Real) = bitstring(v)
        bitsame(X::AbstractArray, Y::AbstractArray) =
            length(X) == length(Y) && all(i -> bits(X[i]) == bits(Y[i]), eachindex(X))
        bitsame(a::Real, b::Real) = bits(a) == bits(b)
        @testset "$T" for T in (Float64, Float32)
            B = P._red_block(T)
            W = P._vwidth(T)
            # The asum kernel folds 8 chains before the horizontal sum, so a block must be a whole
            # number of 8-wide steps or the last block reduces by a different tree than the others.
            @test B % (8 * W) == 0
            ns = (
                B ÷ 2,            # below admission: must not thread, and must still be right
                4B,               # smallest threaded n; exact multiple, no ragged block
                4B + 1,           # ragged final block, scalar tail of one
                4B + W,           # ragged final block, one whole vector step
                2 * nt * B + 3,
            )   # every worker busy, ragged
            @testset "n=$n" for n in ns
                x = randn(T, n)
                y = randn(T, n)
                α = T(0.75)                    # NOT a power of two: 2^j scaling is exact and would
                β = T(2.5)                     # hide an alpha-placement difference between paths.
                P.set_num_threads(1)
                r_dot = P.dot(x, y)
                r_asum = P.asum(x)
                r_nrm2 = P.nrm2(x)
                r_axpy = (t = copy(y); P.axpy!(t, α, x); t)
                r_scal = (t = copy(x); P.scal!(β, t); t)
                # `blascopy!` and `swap!` move bytes and compute nothing, so no partition can change a
                # value — but the SPLIT still has to cover the vector exactly once, which is what these
                # catch: an off-by-one in `_l1_chunk` leaves a stale element behind and shows up here.
                r_cp = (t = similar(y); P.blascopy!(t, x); t)
                r_swx = copy(y)                              # after swap!(x, y), x holds y's values
                r_swy = copy(x)
                r_iamax = P.iamax(x)                         # an INDEX, so equality is already exact
                for nw in (2, nt)
                    P.set_num_threads(nw)
                    @test bitsame(P.dot(x, y), r_dot)
                    @test bitsame(P.asum(x), r_asum)
                    @test bitsame(P.nrm2(x), r_nrm2)
                    @test bitsame((t = copy(y); P.axpy!(t, α, x); t), r_axpy)
                    @test bitsame((t = copy(x); P.scal!(β, t); t), r_scal)
                    @test bitsame((t = similar(y); P.blascopy!(t, x); t), r_cp)
                    @test P.iamax(x) == r_iamax
                    let a = copy(x), b = copy(y)
                        P.swap!(a, b)
                        @test bitsame(a, r_swx)
                        @test bitsame(b, r_swy)
                    end
                end
                P.set_num_threads(1)
            end
            # nrm2's SCALED path (lassq) triggers on data, not on size, so it is reachable at any
            # thread count and needs its own case: the squares overflow, so every block returns a
            # (scale, ssq) pair rather than a plain sum, and the combine rule is what must be
            # worker-count independent.
            let n = 2 * nt * B + 3, big = T(1.0e30) * (T === Float64 ? T(1.0e130) : one(T))
                x = fill(big, n); x[2] = big / 2; x[n] = big / 4
                P.set_num_threads(1)
                want = P.nrm2(x)
                for nw in (2, nt)
                    P.set_num_threads(nw)
                    @test bitsame(P.nrm2(x), want)
                end
                P.set_num_threads(1)
            end
            # iamax seeds EVERY block of its grid from |x[1]|, and that is what keeps netlib's NaN and
            # tie semantics whole under a split. Both hazards are data-dependent rather than
            # size-dependent, so neither is reachable from the random vectors above and both need
            # their own case. Each is checked against the netlib oracle at one thread AND for
            # invariance across worker counts — the oracle alone would pass a library that returns
            # the same wrong index everywhere, and invariance alone would pass one that is
            # consistently wrong.
            let n = 2 * nt * B + 3
                nlref(v) = (
                    d = abs(v[1]); ix = 1;
                    for k in 2:length(v)
                        abs(v[k]) > d && (d = abs(v[k]); ix = k)
                    end; ix
                )
                cases = (
                    # Equal maxima in different blocks: the lower index must win, which is the fold's
                    # strict `>` in block order rather than any per-block property.
                    ("tie across blocks", (t = fill(one(T), n); t[3] = T(9); t[B + 7] = T(9); t)),
                    # A NaN AFTER the max, same shape that broke the tree kernel's fold.
                    ("NaN after the max", (t = fill(one(T), n); t[5] = T(9); t[B + 11] = T(NaN); t)),
                    # A NaN BEFORE the max, in an earlier block: seeding that block from its own first
                    # element would make it report the NaN and the fold would then drop a real maximum
                    # living later in the SAME block.
                    ("NaN before the max", (t = fill(one(T), n); t[B + 11] = T(NaN); t[B + 19] = T(9); t)),
                    # A NaN at position 1 poisons the seed, so no compare can succeed and the answer is
                    # 1 — netlib's behaviour, and every block must report "nothing beat the seed".
                    ("NaN at position 1", (t = fill(one(T), n); t[1] = T(NaN); t[7] = T(9); t)),
                )
                @testset "$nm" for (nm, v) in cases
                    P.set_num_threads(1)
                    want = P.iamax(v)
                    @test want == nlref(v)
                    for nw in (2, nt)
                        P.set_num_threads(nw)
                        @test P.iamax(v) == want
                    end
                    P.set_num_threads(1)
                end
            end
        end
    end
end

# The invariant item above is satisfied perfectly by a library that ignores every thread it is given,
# so it needs a liveness gate beside it. `p.gen` is bumped once per dispatched job and by the driver
# only, so reading it either side of a call says whether the pool ran — no timing, nothing flaky.
@testitem "L1 real: the pool is actually used" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        P.set_num_threads(nt)
        p = P._gemm_pool(Float64)
        ran(f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)
        # SIZE FROM BOTH CONSTANTS THAT GATE THREADING, or this witness and the two items below it
        # prove nothing. `_red_block` only buys enough blocks to divide between workers; `_l1_workers`
        # refuses to thread at all below `_L1_MT_MIN` bytes, and that floor scales with the machine.
        # On an M6 it is 512 KB against the 128 KB `_red_block` alone picks, so every op here declined
        # the pool: this item failed six of seven assertions there while passing in CI, and the
        # lost-claim and allocation items below PASSED VACUOUSLY on a path that never threaded.
        # Single-stream ops (asum, nrm2, scal!, blascopy!) set the requirement; two-stream ones clear
        # it with room to spare.
        n = max(2 * nt * P._red_block(Float64), cld(P._L1_MT_MIN, sizeof(Float64))) + 3
        x = randn(n); y = randn(n)
        # AN SME-ELIGIBLE CALL MUST DECLINE THE POOL, so assert the route rather than assuming the
        # pool always wins. `blas1/level1.jl` takes the SME path BEFORE the pool is consulted, and
        # deliberately: the matrix unit is shared by the cluster, so splitting a call that could own
        # it loses — 503 GFLOP/s owned against 177 threaded-NEON at n=4096 on an M6. The four ops with
        # an SME route therefore use the pool exactly when SME declines them, and the three without
        # one always use it. Off SME hardware every predicate is false and all seven thread, which is
        # the arrangement CI sees.
        pooled(f, sme) = ran(f) == !sme
        @test pooled(() -> P.dot(x, y), P._sme_dot_ok(Float64, n, x, y))
        @test pooled(() -> P.asum(x), P._sme_asum_ok(Float64, n, x))
        @test pooled(() -> P.nrm2(x), false)
        @test pooled(() -> P.axpy!(copy(y), 0.75, x), P._sme_axpy_ok(Float64, n, x, y))
        @test pooled(() -> P.scal!(2.5, copy(x)), P._sme_scal_ok(Float64, n, x))
        @test pooled(() -> P.blascopy!(similar(y), x), false)
        @test pooled(() -> P.swap!(copy(x), copy(y)), false)
        # `iamax` has NO SME route — there is no `_sme_iamax_ok` — so it always uses the pool, on
        # every platform. It is an argmax rather than a reduction: the chunks write block indices and
        # the driver selects with a strict `>` scan in block order.
        @test pooled(() -> P.iamax(x), false)
        P.set_num_threads(1)
    end
end

# THE LOST-CLAIM PATH IS A PATH A THREAD COUNT CAN REACH. One caller wins the pool claim and splits;
# every other caller runs the serial fallback. If that fallback reduced by a different grid, the same
# call would return different bits depending on a race with an unrelated thread — which shipped once
# for gemm (6940a2d3). With this many concurrent callers, losing is the common case.
@testitem "L1 real: concurrent callers that lose the claim still agree bitwise" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @threads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        n = max(2 * nt * P._red_block(Float64), cld(P._L1_MT_MIN, sizeof(Float64))) + 3
        xs = [randn(n) for _ in 1:(4 * nt)]
        P.set_num_threads(1)
        want = [P.dot(xs[i], xs[i]) for i in eachindex(xs)]
        wantn = [P.nrm2(xs[i]) for i in eachindex(xs)]
        P.set_num_threads(nt)
        got = similar(want)
        gotn = similar(wantn)
        @threads for i in eachindex(xs)
            got[i] = P.dot(xs[i], xs[i])
            gotn[i] = P.nrm2(xs[i])
        end
        for i in eachindex(xs)
            @test bitstring(got[i]) == bitstring(want[i])
            @test bitstring(gotn[i]) == bitstring(wantn[i])
        end
        P.set_num_threads(1)
    end
end

# req#10 on the threaded L1 path. Shaped exactly like the gemm item in test/gemm_tests.jl and for the
# same reasons: `@allocated` reads a PROCESS counter that sums every thread, so the minimum over
# several windows is the honest statistic (a per-call leak allocates in every window; a foreign
# allocation lands in some and not others), and the window must sit inside a compiled barrier over
# named arguments or it measures the interpreter's own lookup over `Any`-typed globals.
#
# The partials buffer legitimately grows on the FIRST threaded call of a given block count, so the
# warm-up has to cover that as well as both handoffs — a back-to-back call leaves the workers inside
# their polling window, which is not the same path as a wake from a real park.
@testitem "L1 real: threaded entries are allocation-free at steady state" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        P.set_num_threads(nt)
        n = max(2 * nt * P._red_block(Float64), cld(P._L1_MT_MIN, sizeof(Float64))) + 3
        x = randn(n); y = randn(n)
        a_dot(u, v) = @allocated P.dot(u, v)
        a_asum(u) = @allocated P.asum(u)
        a_nrm2(u) = @allocated P.nrm2(u)
        a_axpy(v, c, u) = @allocated P.axpy!(v, c, u)
        a_scal(c, u) = @allocated P.scal!(c, u)
        for warm in 1:2
            P.dot(x, y); P.asum(x); P.nrm2(x); P.axpy!(y, 0.75, x); P.scal!(2.5, x)
            warm == 1 && sleep(0.05)      # second pass wakes the workers from a real park
        end
        @test minimum(a_dot(x, y) for _ in 1:8) == 0
        @test minimum(a_asum(x) for _ in 1:8) == 0
        @test minimum(a_nrm2(x) for _ in 1:8) == 0
        @test minimum(a_axpy(y, 0.75, x) for _ in 1:8) == 0
        @test minimum(a_scal(1.0, x) for _ in 1:8) == 0
        P.set_num_threads(1)
        @test P.get_num_threads() == 1
    end
end

# req#11 FOR THE COMPLEX REDUCTIONS. `dzasum` and `dznrm2` reinterpret the vector to 2n reals and run
# the real blocked kernel, so they are split by the same fixed block grid the real ops are — and that
# makes them subject to the same invariant, which the real item above cannot cover because it only
# loops the real types. Without this item the complex reductions thread with nothing asserting that a
# worker count cannot change a bit.
#
# THE LADDER IS IN COMPLEX ELEMENTS AND MUST BE, because the grid acts on the REINTERPRETED length. A
# block boundary at real index `4B` is complex index `2B`, so every rung of the real ladder halves.
# Writing the real rungs here would put all five of them in the interior of a block and the ragged
# cases — the ones the invariant actually turns on — would never be exercised.
@testitem "L1 complex reductions: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        bits(v::Real) = bitstring(v)
        bitsame(a::Real, b::Real) = bits(a) == bits(b)
        @testset "$T" for T in (ComplexF64, ComplexF32)
            R = real(T)
            B = P._red_block(R)                 # the grid is the REAL element's, not the complex one
            W = P._vwidth(R)
            @test B % (8 * W) == 0              # same 8-chain requirement as the real item
            @test iseven(B)                     # or a block boundary could split a complex element
            ns = (
                B ÷ 4,                        # 2n < B: below admission, must not thread, still right
                2B,                           # 2n = 4B: smallest threaded, exact multiple
                2B + 1,                       # 2n = 4B+2: ragged final block, one complex element
                2B + W ÷ 2,                   # 2n = 4B+W: ragged by one whole vector step
                nt * B + 1,
            )                   # every worker busy, ragged
            @testset "n=$n" for n in ns
                x = randn(T, n)
                P.set_num_threads(1)
                r_asum = P.asum(x)
                r_nrm2 = P.nrm2(x)
                for nw in (2, nt)
                    P.set_num_threads(nw)
                    @test bitsame(P.asum(x), r_asum)
                    @test bitsame(P.nrm2(x), r_nrm2)
                end
                P.set_num_threads(1)
            end
            # A WITNESS THAT THE SPLIT RAN. Without it every assertion above passes on a library that
            # declined to thread, which is how a silent gap reports green.
            #
            # SIZE FROM BOTH CONSTANTS THAT GATE THREADING, as in the real item above. `_red_block`
            # only buys enough blocks to divide between workers; `_l1_workers` refuses to thread at
            # all below `_L1_MT_MIN` bytes, and that floor is `4 * _L1_BYTES`, so it scales with the
            # machine — 128 KB where L1 is 32 KB, 512 KB where L1 is 128 KB. The ladder's `2B` clears
            # the block requirement and misses the byte floor by 8x on a large-L1 box, where both
            # types then witnessed nothing.
            #
            # The grid acts on the REINTERPRETED 2n reals, so the byte floor is `2n * sizeof(R)` and
            # the size solves for `n`. No route predicate belongs here, unlike the real item:
            # `_asum` consults `_sme_asum_ok(_et(x), …)` with the COMPLEX element type and that
            # predicate requires `Float64`, so a complex reduction cannot take the SME path on any
            # machine and `!sme` would be a constant.
            # One block of margin past the floor: solving it exactly puts the witness on the cut it
            # depends on, where `bytes < _L1_MT_MIN` decides on a single byte.
            nwit = max(2B, cld(P._L1_MT_MIN, 2 * sizeof(R)) + B)
            @test 2 * nwit * sizeof(R) > P._L1_MT_MIN   # clears the byte floor `_l1_workers` applies
            @test cld(2 * nwit, B) ÷ 2 >= 2             # enough whole blocks for two workers
            xw = randn(T, nwit)
            p = P._gemm_pool(R)
            P.set_num_threads(nt)
            g0 = @atomic p.gen
            P.asum(xw)
            @test (@atomic p.gen) != g0
            P.set_num_threads(1)
        end
        P.set_num_threads(1)
    end
end

# `_simd2` admits any two contiguous real vectors of one element type, whichever mix of Array, PtrVector
# and raw Ptr carries them; the kernels read them through `_ptr`, so every pairing must agree with the
# plain-Array result.
@testitem "Level-1 SIMD kernels accept mixed Array/PtrVector/Ptr operands" begin
    using PureBLAS
    P = PureBLAS
    carriers = (
        v -> v, v -> P.PtrVector(pointer(v), length(v)), v -> pointer(v),
    )
    for T in (Float32, Float64), n in (1, 7, 64, 1000), cx in carriers, cy in carriers
        x = randn(T, n); y = randn(T, n); a = T(1.5)
        tol = 8 * eps(T) * (1 + maximum(abs, y) + abs(a) * maximum(abs, x))
        y1 = copy(y); GC.@preserve x y1 P._axpy!(n, a, cx(x), 1, cy(y1), 1)
        @test maximum(abs, y1 .- (y .+ a .* x)) <= tol
        y2 = copy(y); GC.@preserve x y2 P._copy!(n, cx(x), 1, cy(y2), 1)
        @test y2 == x
        x3 = copy(x); y3 = copy(y); GC.@preserve x3 y3 P._swap!(n, cx(x3), 1, cy(y3), 1)
        @test x3 == y && y3 == x
        d = GC.@preserve x y P._dotu(n, cx(x), 1, cy(y), 1)
        @test abs(d - sum(Float64.(x) .* Float64.(y))) <= 16 * eps(T) * n * (1 + maximum(abs, x) * maximum(abs, y))
    end
end

# `_copy_simd!` stores half vectors past L1 when `_COPY_HALVES` is set and both operands sit at a
# multiple of the vector size. `_copy_halves!` is called directly so the half-store loop runs on every
# machine, and the entry is checked on both sides of each condition.
@testitem "copy: half-vector stores move the same bytes" begin
    using PureBLAS
    P = PureBLAS
    for T in (Float32, Float64)
        W = P._vwidth(T); step = 4W
        for n in (0, 1, step - 1, step, step + 1, 5 * step + 3, 1000)
            x = randn(T, n + 3); y = fill(T(-7), n + 3)
            for (ox, oy) in ((0, 0), (1, 0), (0, 1), (1, 1))
                fill!(y, T(-7))
                k = GC.@preserve x y P._copy_halves!(n, pointer(x) + ox * sizeof(T), pointer(y) + oy * sizeof(T))
                @test k == n - n % step
                @test view(y, (oy + 1):(oy + k)) == view(x, (ox + 1):(ox + k))
                @test all(==(T(-7)), view(y, (oy + k + 1):(n + 3)))     # nothing past the whole steps
                @test all(==(T(-7)), view(y, 1:oy))
            end
        end
        # The entry, on both sides of the L1 size, at aligned and unaligned starts, with ragged ends.
        n1 = P._L1_BYTES ÷ sizeof(T)
        for n in (n1 - 1, n1, n1 + 1, n1 + step + 3, 3 * n1 + 5), ox in (0, 1, W), oy in (0, 1, W)
            x = randn(T, n + 2W); y = fill(T(-7), n + 2W)
            P.blascopy!(view(y, (oy + 1):(oy + n)), view(x, (ox + 1):(ox + n)))
            @test view(y, (oy + 1):(oy + n)) == view(x, (ox + 1):(ox + n))
            @test all(==(T(-7)), view(y, 1:oy)) && all(==(T(-7)), view(y, (oy + n + 1):(n + 2W)))
        end
        # NaN payloads and signed zeros are bytes like any other.
        x = collect(reinterpret(T, rand(T === Float64 ? UInt64 : UInt32, 2 * n1))); y = similar(x)
        P.blascopy!(y, x)
        @test reinterpret(T === Float64 ? UInt64 : UInt32, y) == reinterpret(T === Float64 ? UInt64 : UInt32, x)
    end
    z = randn(ComplexF64, P._L1_BYTES ÷ 8 + 5); w = similar(z)
    P.blascopy!(w, z)
    @test w == z
    alloc(w, z) = @allocated P.blascopy!(w, z)
    alloc(w, z)
    @test alloc(w, z) == 0
end
