# α for the trmm threading items (`trmm!` computes `B := α·op(A)·B`). Not 1, or the
# `isone(alpha) || _scal_all!` lines never run; not ±2^j, or `Σ (α·aᵢ)·bᵢ` — what `_gemm_core!`
# computes, folding α into `_pack_A!` — matches the shipping `α·Σ (aᵢ·bᵢ)` bit for bit. Otherwise
# arbitrary: the guard is the requirement. `abs` because `significand(-4.0)` is -1.0.
@testmodule L3Alpha begin
    const ALPHA = 3.7
    (isfinite(ALPHA) && !iszero(ALPHA) && abs(significand(ALPHA)) != 1) || error(
        "L3Alpha.ALPHA = $ALPHA is zero, non-finite, or ±2^j: scaling by it is exact, so a " *
            "misplaced alpha returns the same bits and the trmm threading items cannot see it"
    )
end

@testitem "trmm vs OpenBLAS (all side/uplo/trans/diag)" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    tol(::Type{T}) where {T} = sqrt(eps(real(T))) * 50
    @testset "$T s=$side u=$ul t=$ta d=$dg ($m×$n)" for T in (Float32, Float64, ComplexF64),
            side in ('L', 'R'), ul in ('U', 'L'), ta in ('N', 'T', 'C'), dg in ('N', 'U'),
            # last 3 sizes exercise the packed complex-trmm remainder column-tile (k%_CNR ∈ {2,4}) at
            # both uplo (upper-N deep-remainder / lower-N shallow) with a non-mr-multiple m (bottom-row mask).
            (m, n) in ((4, 3), (33, 33), (80, 50), (130, 96), (50, 56), (66, 112), (128, 64))

        (T <: Real && ta == 'C') && continue
        k = side == 'L' ? m : n
        A = randn(T, k, k); X = randn(T, m, n)
        for al in (one(T), T(0.7))
            Br = copy(X); B.trmm!(side, ul, ta, dg, al, A, Br)
            Bp = copy(X); PureBLAS.trmm!(Bp, A; side, uplo = ul, transA = ta, diag = dg, alpha = al)
            @test norm(Bp - Br) <= tol(T) * (norm(Br) + 1)
        end
    end
end

@testitem "trsm vs OpenBLAS (all side/uplo/trans/diag)" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    tol(::Type{T}) where {T} = sqrt(eps(real(T))) * 200   # solves amplify; looser than trmm
    @testset "$T s=$side u=$ul t=$ta d=$dg ($m×$n)" for T in (Float32, Float64, ComplexF64),
            side in ('L', 'R'), ul in ('U', 'L'), ta in ('N', 'T', 'C'), dg in ('N', 'U'),
            (m, n) in ((4, 3), (33, 33), (80, 50), (130, 96))

        (T <: Real && ta == 'C') && continue
        k = side == 'L' ? m : n
        A = randn(T, k, k)                                # diagonally dominant ⇒ well-conditioned
        for i in 1:k
            A[i, i] += (3 + k) * sign(real(A[i, i]) + 0.1)
        end
        X = randn(T, m, n)
        for al in (one(T), T(0.8))
            Br = copy(X); B.trsm!(side, ul, ta, dg, al, A, Br)
            Bp = copy(X); PureBLAS.trsm!(Bp, A; side, uplo = ul, transA = ta, diag = dg, alpha = al)
            @test norm(Bp - Br) <= tol(T) * (norm(Br) + 1)
        end
    end
end

@testitem "trmm/trsm dimension checks + AD" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    @test_throws DimensionMismatch PureBLAS.trmm!(randn(4, 3), randn(5, 5))           # A k≠4
    @test_throws DimensionMismatch PureBLAS.trsm!(randn(4, 3), randn(4, 4); side = 'R')  # A k≠3
    # AD-traceable through the generic path: differentiate the transformed matrix B (Dual flows
    # through; A constant). B must carry the Dual type to hold op(A)·B / op(A)⁻¹·B.
    A = randn(5, 5) + 6I; X = randn(10)
    gm = ForwardDiff.gradient(x -> sum(PureBLAS.trmm!(reshape(copy(x), 5, 2), A; uplo = 'U')), X)
    gs = ForwardDiff.gradient(x -> sum(PureBLAS.trsm!(reshape(copy(x), 5, 2), A; uplo = 'U')), X)
    @test length(gm) == 10 && all(isfinite, gm)
    @test length(gs) == 10 && all(isfinite, gs)
end

@testitem "syrk/herk vs OpenBLAS" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    tri(M, up) = up ? triu(M) : tril(M)
    @testset "syrk $T $ul $tr ($n,$k)" for T in (Float32, Float64, ComplexF64),
            ul in ('U', 'L'), tr in ('N', 'T'), (n, k) in ((5, 7), (60, 40), (100, 100), (130, 70))
        A = tr == 'N' ? randn(T, n, k) : randn(T, k, n)
        C0 = randn(T, n, n); C0 = C0 + transpose(C0); al = T(0.7); be = T(0.3)
        Cr = copy(C0); B.syrk!(ul, tr, al, A, be, Cr)
        Cp = copy(C0); PureBLAS.syrk!(Cp, A; uplo = ul, trans = tr, alpha = al, beta = be)
        @test norm(tri(Cr - Cp, ul == 'U')) <= sqrt(eps(real(T))) * 100 * (norm(Cr) + 1)
    end
    @testset "herk $ul $tr ($n,$k)" for ul in ('U', 'L'), tr in ('N', 'C'),
            (n, k) in ((5, 7), (80, 50), (120, 120))
        A = tr == 'N' ? randn(ComplexF64, n, k) : randn(ComplexF64, k, n)
        C0 = randn(ComplexF64, n, n); C0 = C0 + adjoint(C0); al = 0.7; be = 0.4
        Cr = copy(C0); B.herk!(ul, tr, al, A, be, Cr)
        Cp = copy(C0); PureBLAS.herk!(Cp, A; uplo = ul, trans = tr, alpha = al, beta = be)
        @test norm(tri(Cr - Cp, ul == 'U')) <= 1.0e-9 * (norm(Cr) + 1)
    end
end

@testitem "symm/hemm vs OpenBLAS" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    @testset "symm $T $side $ul ($n,$m)" for T in (Float32, Float64, ComplexF64),
            side in ('L', 'R'), ul in ('U', 'L'), (n, m) in ((5, 4), (60, 40), (100, 100), (130, 70))
        k = side == 'L' ? n : m
        A = randn(T, k, k); A = A + transpose(A)
        Bm = randn(T, n, m); C0 = randn(T, n, m); al = T(0.7); be = T(0.3)
        Cr = copy(C0); B.symm!(side, ul, al, A, Bm, be, Cr)
        Cp = copy(C0); PureBLAS.symm!(Cp, A, Bm; side, uplo = ul, alpha = al, beta = be)
        @test norm(Cr - Cp) <= sqrt(eps(real(T))) * 100 * (norm(Cr) + 1)
    end
    @testset "hemm $side $ul ($n,$m)" for side in ('L', 'R'), ul in ('U', 'L'),
            (n, m) in ((5, 4), (80, 50), (120, 120))
        k = side == 'L' ? n : m
        A = randn(ComplexF64, k, k); A = A + adjoint(A)
        Bm = randn(ComplexF64, n, m); C0 = randn(ComplexF64, n, m); al = 0.7 + 0.2im; be = 0.3 - 0.1im
        Cr = copy(C0); B.hemm!(side, ul, al, A, Bm, be, Cr)
        Cp = copy(C0); PureBLAS.hemm!(Cp, A, Bm; side, uplo = ul, alpha = al, beta = be)
        @test norm(Cr - Cp) <= 1.0e-9 * (norm(Cr) + 1)
    end
end

@testitem "syr2k/her2k vs OpenBLAS" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    tri(M, up) = up ? triu(M) : tril(M)
    @testset "syr2k $T $ul $tr ($n,$k)" for T in (Float32, Float64, ComplexF64),
            ul in ('U', 'L'), tr in ('N', 'T'), (n, k) in ((5, 7), (60, 40), (100, 100), (130, 70))
        A = tr == 'N' ? randn(T, n, k) : randn(T, k, n); Bm = tr == 'N' ? randn(T, n, k) : randn(T, k, n)
        C0 = randn(T, n, n); C0 = C0 + transpose(C0); al = T(0.7); be = T(0.3)
        Cr = copy(C0); B.syr2k!(ul, tr, al, A, Bm, be, Cr)
        Cp = copy(C0); PureBLAS.syr2k!(Cp, A, Bm; uplo = ul, trans = tr, alpha = al, beta = be)
        @test norm(tri(Cr - Cp, ul == 'U')) <= sqrt(eps(real(T))) * 100 * (norm(Cr) + 1)
    end
    @testset "her2k $ul $tr ($n,$k)" for ul in ('U', 'L'), tr in ('N', 'C'),
            (n, k) in ((5, 7), (80, 50), (120, 120))
        A = tr == 'N' ? randn(ComplexF64, n, k) : randn(ComplexF64, k, n)
        Bm = tr == 'N' ? randn(ComplexF64, n, k) : randn(ComplexF64, k, n)
        C0 = randn(ComplexF64, n, n); C0 = C0 + adjoint(C0); al = 0.7 + 0.2im; be = 0.4
        Cr = copy(C0); B.her2k!(ul, tr, al, A, Bm, be, Cr)
        Cp = copy(C0); PureBLAS.her2k!(Cp, A, Bm; uplo = ul, trans = tr, alpha = al, beta = be)
        @test norm(tri(Cr - Cp, ul == 'U')) <= 1.0e-9 * (norm(Cr) + 1)
    end
end

@testitem "syrk/syr2k large-n packed path vs OpenBLAS" begin
    using PureBLAS, LinearAlgebra            # n>448 triggers the single-pass packed kernel + _microkernel_tri!
    import LinearAlgebra.BLAS as B
    tri(M, up) = up ? triu(M) : tril(M)
    @testset "$op $ul $tr ($n,$k)" for op in (:syrk, :syr2k), ul in ('U', 'L'), tr in ('N', 'T'),
            (n, k) in ((500, 300), (512, 512), (700, 128), (513, 600))
        A = tr == 'N' ? randn(n, k) : randn(k, n)
        C0 = randn(n, n); C0 = C0 + transpose(C0); al = 0.8; be = 0.3
        if op === :syrk
            Cr = copy(C0); B.syrk!(ul, tr, al, A, be, Cr)
            Cp = copy(C0); PureBLAS.syrk!(Cp, A; uplo = ul, trans = tr, alpha = al, beta = be)
            @test norm(tri(Cr - Cp, ul == 'U')) <= 1.0e-8 * (norm(Cr) + 1)
        else
            Bm = tr == 'N' ? randn(n, k) : randn(k, n)
            Cr = copy(C0); B.syr2k!(ul, tr, al, A, Bm, be, Cr)
            Cp = copy(C0); PureBLAS.syr2k!(Cp, A, Bm; uplo = ul, trans = tr, alpha = al, beta = be)
            @test norm(tri(Cr - Cp, ul == 'U')) <= 1.0e-8 * (norm(Cr) + 1)
        end
    end
end

# Regression: the complex trsm pointer bases (`_trsm_cgt_L!`, `_trsm_cmplx_dLN!`, `_dRN!`, `_dRC!`) used
# to be gated on `eltype(B)` ALONE. They reinterpret A as `Ptr{eltype(B)}`, so a Float64 or ComplexF32 A
# paired with a ComplexF64 B was read at the wrong element width and ran ~2x off A's allocation, quietly
# returning NaN. LBT/Mode-1 callers always match eltypes, so nothing in the suite exercised it — it was
# found by adversarial review (2026-08-02). Mismatched eltypes must fall through to the generic path and
# still produce the promoted answer.
@testitem "trsm mixed-eltype A/B does not take the complex pointer bases" begin
    using LinearAlgebra, PureBLAS
    T = ComplexF64
    for (ul, sd, ta) in (
                ('U', 'L', 'N'), ('L', 'L', 'N'), ('U', 'R', 'N'),
                ('L', 'R', 'N'), ('U', 'R', 'C'), ('L', 'R', 'C'),
            ), At in (Float64, ComplexF32)
        k, n = 64, 8                                    # k > _ZGT_W and > any direct-base cutoff
        A = At <: Real ? triu(rand(At, k, k) .+ At(4)) : (rand(At, k, k) + At(4) * I)
        B = sd == 'L' ? rand(T, k, n) : rand(T, n, k)
        X = copy(B)
        PureBLAS.trsm!(X, A; side = sd, uplo = ul, transA = ta)
        @test all(isfinite, X)
        R = copy(B)
        LinearAlgebra.BLAS.trsm!(sd, ul, ta, 'N', one(T), Matrix{T}(A), R)
        @test norm(X - R) <= 1.0e-10 * (norm(R) + 1)
    end
end

# The complex gemmtrsm leaf solves LOWER natively (`Val(true)`). It must read only the strictly-lower part
# (plus the diagonal when non-unit): an A poisoned with NaN above the diagonal must still give the right
# answer, and poisoning one strictly-lower entry must bite (positive control — the test can fail).
@testitem "complex gemmtrsm leaf: native lower is correct and never reads above the diagonal" begin
    using PureBLAS, LinearAlgebra
    # THE LEAF IS WIDTH-GATED. It needs an in-register WxW transpose and only `_tr8x8`/`_tr4x4`
    # exist, so `_ZGT_ON` is false at any other vector width and the dLN base runs instead. Calling
    # `_trsm_cgt_L!` there raises from the missing transpose rather than testing anything.
    if !PureBLAS._ZGT_ON
        @test_skip "complex gemmtrsm leaf is off at _ZGT_W=$(PureBLAS._ZGT_W)"
    else
        T = ComplexF64
        for k in (1, 7, 8, 9, 17, 32, 64), m in (1, 5, 8, 18), unit in (true, false)
            L = tril(randn(T, k, k), -1) + 4I
            Lp = copy(L)
            for j in 1:k, i in 1:(j - 1)
                Lp[i, j] = T(NaN, NaN)
            end
            unit && for i in 1:k
                Lp[i, i] = T(NaN, NaN)
            end
            B0 = randn(T, k, m)
            R = copy(B0); LinearAlgebra.BLAS.trsm!('L', 'L', 'N', unit ? 'U' : 'N', one(T), unit ? tril(L, -1) + I : L, R)
            X = copy(B0); PureBLAS._trsm_cgt_L!(Val(true), unit, k, Lp, X)
            @test all(isfinite, X)
            @test norm(X - R) <= 1.0e-10 * (norm(R) + 1)
            Xp = copy(B0); PureBLAS.trsm!(Xp, Lp; side = 'L', uplo = 'L', transA = 'N', diag = unit ? 'U' : 'N')
            @test norm(Xp - R) <= 1.0e-10 * (norm(R) + 1)
            if k > 1
                C = copy(Lp); C[k, 1] = T(NaN, NaN)
                Y = copy(B0); PureBLAS._trsm_cgt_L!(Val(true), unit, k, C, Y)
                @test !all(isfinite, Y)
            end
        end
    end
end

# Regression: the side-L ragged-column-tail arm (level3.jl, the `1 < nrhs < _vwidth` widening branch)
# used to stage B into the SAME owned buffer that the complex `_trsm!` path takes for `_trtri!`'s
# output. `_trtri!` then wrote A⁻¹ over the staged right-hand side and trsm! returned garbage —
# measured relative error ~1.0, not a rounding difference.
#
# Two properties made it invisible to the existing tests, and both are why this item is shaped the way
# it is. It needs nrhs STRICTLY BETWEEN 1 and `_vwidth(T)` (so ComplexF32 with its 8 lanes, nrhs 2..7 —
# the common nrhs=1 and nrhs≥8 both miss it), and it is HISTORY-DEPENDENT on the scratch buffer's grown
# size: nrhs=5/transA='T' was correct on the first call and wrong on the second. So each case is solved
# TWICE against the same oracle, and a single-call check would not have caught the original bug.
@testitem "trsm! side-L ragged column tail does not alias the trtri scratch (both calls)" begin
    using PureBLAS, LinearAlgebra
    for T in (ComplexF32, ComplexF64, Float32, Float64)
        w = PureBLAS._vwidth(T)
        w <= 2 && continue
        for k in (32, 48), nrhs in 2:min(w - 1, 6), tA in ('N', 'T', 'C')
            T <: Real && tA == 'C' && continue
            A = tril(randn(T, k, k)) + T(k) * I
            B0 = randn(T, k, nrhs)
            opA = tA == 'N' ? A : (tA == 'T' ? transpose(A) : adjoint(A))
            oracle = opA \ B0
            tol = (T <: Union{Float32, ComplexF32}) ? 1.0f-3 : 1.0e-9
            for rep in 1:2                      # the 2nd call is the one that used to corrupt
                B = copy(B0)
                PureBLAS.trsm!(B, A; side = 'L', uplo = 'L', transA = tA, diag = 'N', alpha = one(T))
                @test isapprox(B, oracle; rtol = tol)
            end
        end
    end
end

# The fused side-L leaf reads U in place when the columns of A that hold it span at most half of L2 and
# from a compact copy otherwise. Both feed the slabs the same values in the same order, so the result
# must not depend on the column stride of A.
@testitem "trsm! side-L fused leaf: in-place and packed U agree bitwise" begin
    using PureBLAS, LinearAlgebra
    for k in (33, 50, 100, 128), nrhs in (1, 4, 24, 100), unit in ('N', 'U')
        A = triu(randn(k, k)) + k * I
        ldw = cld(PureBLAS._L2_BYTES, 8 * k) + 1               # k·ldw elements exceed L2: the leaf packs
        P = fill(NaN, ldw, k); P[1:k, 1:k] .= A
        B0 = randn(k, nrhs)
        X = PureBLAS.trsm!(copy(B0), A; side = 'L', uplo = 'U', diag = unit)
        Xw = PureBLAS.trsm!(copy(B0), view(P, 1:k, 1:k); side = 'L', uplo = 'U', diag = unit)
        @test X == Xw
        @test isapprox(X, (unit == 'U' ? UnitUpperTriangular(A) : UpperTriangular(A)) \ B0; rtol = 1.0e-9)
    end
end

# Regression: the side-R pad arm (level3.jl, the `_potrf_needs_pad` branch of `_trsm_right!`) copied A's
# lower triangle into `_trsm_rpack`'s buffer and then held that view ACROSS `_trsm_rl_fused_drv!`, which
# claims `_trsm_rpack` AGAIN as its own solve scratch (`scratch=true`). Same field, same base pointer, so
# the leaf wrote the solution over the coefficients it was still reading. Fixed by the `rpad` /
# `_trsm_rpad` field split — same shape, and same fix, as the `trsmw` bug above.
#
# Two properties shape this item. (1) The arm is gated on `_RL_MR_LIVE > _NVREG` — the leaf only spills,
# and so only pays for the de-aliasing copy, on a 16-register AVX2 file (18 > 16); with AVX-512's 32 it is
# DEAD CODE. This item therefore cannot execute the bug on an AVX-512 box and says so via @test_skip
# instead of passing vacuously. (2) Like `trsmw` it is history-dependent: the inner claim asks for
# mc0 = max(_vwidth, (_L2_BYTES÷2)÷(k·8)) rows, which on a 512 KiB-L2 part exceeds the outer claim and
# REALLOCATES on the first call — only the second call finds the buffer already grown and aliases. Hence
# two solves per shape; a single-call check would not have caught it.
@testitem "trsm! side-R pad arm does not alias the fused-leaf scratch (AVX2 only)" begin
    using PureBLAS, LinearAlgebra
    if PureBLAS._RL_MR_LIVE <= PureBLAS._NVREG
        @info "side-R pad arm is dead on this CPU — it needs a spilling leaf (_RL_MR_LIVE > _NVREG), \
            true only on a 16-register AVX2 file. No runtime test can reach the branch here; the static \
            guard is test/workspace_lint_tests.jl." _RL_MR_LIVE = PureBLAS._RL_MR_LIVE _NVREG = PureBLAS._NVREG
        @test_skip PureBLAS._RL_MR_LIVE > PureBLAS._NVREG
    else
        # Shapes DERIVED from the guards, not hardcoded, so this reaches the arm on any AVX2 box:
        # `_potrf_needs_pad` wants lda·8 a multiple of a quarter L1 way and k ≥ 128; `_alias_ld` (which
        # selects the aliasing `scratch=true` leaf) wants ldb a multiple of a whole L1 way in doubles.
        ks = max(1, PureBLAS._L1_WAY_BYTES >> 5)          # lda granularity, in Float64 elements
        k = ks * cld(128, ks)
        m = PureBLAS._L1_WAY_D
        A = tril(randn(k, k)) + k * I
        B0 = randn(m, k)
        # Witnesses: assert the branch is actually reached before trusting the numbers below.
        @test PureBLAS._potrf_needs_pad(A, k)
        @test PureBLAS._alias_ld(stride(B0, 2))
        @test k > PureBLAS._trsm_dbase() && k <= PureBLAS._trsm_r_fuse() && m > PureBLAS._trsm_ncut_r()
        oracle = B0 / transpose(A)
        for rep in 1:2                                     # the 2nd call is the one that used to corrupt
            B = copy(B0)
            PureBLAS.trsm!(B, A; side = 'R', uplo = 'L', transA = 'T', diag = 'N', alpha = 1.0)
            @test isapprox(B, oracle; rtol = 1.0e-9)
        end
    end
end

# A side-R worker is handed a ROW BAND of B and routes from `nroute`, the whole problem's row count,
# so it takes the algorithm the unsplit solve takes. Bands round to `_MR·W`, which is FINER than the
# `_SME_MR` modulus the SME recursion asks for, so a band's own height can fail that modulus where
# the unsplit height passes it — at m=2048 with three workers the bands are 680/684/684. A band
# routing on its own height takes the fused leaf while the unsplit call recurses, and leaf and
# recursion sum in a different order, so the result would depend on the worker count.
#
# THE WORKER COUNT, NOT A RAGGED `m`, IS WHAT REACHES THIS: every band is a whole `_MR·W` block, and
# only some worker counts make them whole `_SME_MR` blocks as well. `k` must be at least 64, because
# `_sme_tile_ok` needs `min(m, k÷2) ≥ 2·_SME_MR` before the recursion is eligible at all.
@testitem "trmm side-L: a concurrent caller that loses the claim still multiplies a TRIANGLE" tags = [:checks] setup = [L3Alpha] begin
    using PureBLAS, LinearAlgebra, Base.Threads
    P = PureBLAS
    if Threads.nthreads() < 2
        @test_skip Threads.nthreads() >= 2
    else
        # Without a `_MT_KIND_TRMM` branch a claim-loser falls through to `_gemm_core!` — a full
        # product, reading A's unreferenced triangle and ignoring an implicit unit diagonal. A lone
        # caller always wins the claim, so only concurrency reaches it.
        #
        # The strictly upper triangle is unreferenced at `uplo='L'`, so it carries a sentinel a full
        # product would read; the positive control below shows it clears `rtol`. Not NaN: the pack
        # buffers and arena are shared, so a NaN reaching one fails an unrelated item instead.
        # The reference uses the CLEAN matrix, or it would also be asserting that OpenBLAS never
        # reads that triangle. `diag='U'` is covered because a gemm cannot honour a unit diagonal.
        _SENTINEL = 1.0e6
        nt = min(4, Threads.nthreads())
        P.set_num_threads(nt)
        k = 4 * P._TRMM_BASE_R
        n = max(2 * P._NR, 2 * cld(P._gemm_mt_work(), k * k))
        Aref = tril(randn(k, k)) + k * I          # referenced half only; the other half is zero
        A = copy(Aref)
        for c in 1:k, r in 1:(c - 1)
            A[r, c] = _SENTINEL                   # strictly upper: never referenced for uplo='L'
        end
        B0 = randn(k, n)
        # vs OpenBLAS, which sums in a different order: a length-k dot errs by order k·eps.
        rtol = 8 * k * eps(Float64)
        # α ≠ 1 catches a loser that skipped its scale; placement is O(eps), invisible at rtol.
        alpha = L3Alpha.ALPHA
        for dg in ('N', 'U')
            ref = copy(B0)
            BLAS.trmm!('L', 'L', 'N', dg, alpha, Aref, ref)
            @test all(isfinite, ref)              # the sentinel can only fire on a read of A's upper half
            # POSITIVE CONTROL: the wrong answer the missing branch produced, shown rejected.
            bad = similar(ref)
            BLAS.gemm!('N', 'N', alpha, A, B0, 0.0, bad)
            @test !isapprox(bad, ref; rtol)
            outs = [copy(B0) for _ in 1:nt]
            Threads.@threads :static for t in 1:nt
                for _ in 1:2
                    copyto!(outs[t], B0)
                    P.trmm!(outs[t], A; side = 'L', uplo = 'L', transA = 'N', diag = dg, alpha = alpha)
                end
            end
            for t in 1:nt
                @test isapprox(outs[t], ref; rtol)
            end
        end
        P.set_num_threads(1)
    end
end

@testitem "trmm side-L: bit-identical at every thread count" tags = [:checks] setup = [L3Alpha] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    if nthreads() < 2
        @test_skip "needs ≥2 julia threads"
    else
        bitsame(X, Y) = all(i -> reinterpret(UInt64, X[i]) === reinterpret(UInt64, Y[i]), eachindex(X))
        # Side L splits the COLUMNS of B, and the one thing that could make a band disagree with the
        # unsplit call is the off-diagonal `_gemm_acc!`, whose kernel choice reads `n`. The band
        # carries the parent's width as a route token, so these must agree bit for bit.
        #
        # liveness-ok: this route's admission is decided by `_trsm_workers` against `_gemm_mt_work()`,
        # not by `_L1_MT_MIN` (a BLAS-1 byte floor) and not by an SME predicate (side L has none).
        # The item asks the entry's OWN predicates below — `_trmm_left_owns` and `_trsm_workers` —
        # and skips when they decline, so the gate is consulted rather than guessed.
        #
        # `_trmm_left_band!` picks the packed driver above `_TRMM_PACK_MIN` and the recursion at or
        # below it, and the cut depends on the machine, so one k is derived from it to land above it on
        # every host.
        lo = P._TRMM_BASE_R + 1
        # One k per region the route serves. Below `_TRMM_BASE_R` a band is a column slice of a BASE
        # kernel while the serial call takes `trmm!`'s tiny path — a different pair to hold equal.
        ks = (P._TRMM_BASE_R ÷ 2, max(lo, 4 * P._TRMM_BASE_R), 2 * P._TRMM_PACK_MIN)
        for k in ks
            # the narrowest B that clears the flop floor, doubled so the floor is not the thing under test
            n = max(2 * P._NR, 2 * cld(P._gemm_mt_work(), k * k))
            # LIVENESS, read from the pool's own publish counter rather than from a buffer. `gen` is
            # bumped to publish a job and its low bits carry the worker count, so a bumped `gen` with
            # nw > 1 means a split actually ran. This cannot be satisfied by a build that threads
            # nothing, which is how this class of item goes quiet — and unlike a pack-slot count it does
            # not assume WHICH route serves the call, so it needs no per-host guard.
            #
            # It is still guarded on whether the entry ARMS, using the entry's own worker function: a
            # host whose floor declines this shape would otherwise fail for threading correctly.
            # ARMED MEANS THE ENTRY'S WHOLE CONDITION, not just the worker count. Asking only
            # `_trsm_workers` is how this item once failed on a host that declined the k it had chosen:
            # the workers said yes, the entry said no, and the witness then asserted that a job the entry
            # had declined to publish had been published. `_trmm_left_owns` IS that condition, so the
            # item and the entry cannot drift apart.
            A = triu(randn(k, k)) + k * I
            B0 = randn(k, n)
            P.set_num_threads(max(2, nthreads()))
            armed = P._trmm_left_owns(A, B0, 'N', true, k) && P._trsm_workers(k, n) > 1
            P.set_num_threads(1)
            r = copy(B0); P.trmm!(r, A; side = 'L', uplo = 'U', transA = 'N', diag = 'N', alpha = L3Alpha.ALPHA)
            if armed
                pool = P._gemm_pool(Float64)
                P.set_num_threads(max(2, nthreads()))
                g0 = @atomic pool.gen
                Bw = copy(B0); P.trmm!(Bw, A; side = 'L', uplo = 'U', transA = 'N', diag = 'N', alpha = L3Alpha.ALPHA)
                g1 = @atomic pool.gen
                @test g1 != g0                               # a job was published
                @test P._mt_gen_nw(g1) > 1                   # and with more than one worker
            else
                @test_skip "the amortisation floor declines this shape on this host"
            end
            for up in ('L', 'U'), tr in ('N', 'T'), dg in ('N', 'U')
                G = up == 'U' ? triu(randn(k, k)) + k * I : tril(randn(k, k)) + k * I
                X0 = randn(k, n)
                P.set_num_threads(1)
                ref = copy(X0); P.trmm!(ref, G; side = 'L', uplo = up, transA = tr, diag = dg, alpha = L3Alpha.ALPHA)
                for nt in 2:nthreads()
                    P.set_num_threads(nt)
                    g = copy(X0); P.trmm!(g, G; side = 'L', uplo = up, transA = tr, diag = dg, alpha = L3Alpha.ALPHA)
                    @test bitsame(g, ref)
                end
            end
        end     # for k in ks
        P.set_num_threads(1)
    end
end

@testitem "trmm side-R: bit-identical at every thread count" tags = [:checks] setup = [L3Alpha] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    if nthreads() < 2
        @test_skip "needs ≥2 julia threads"
    else
        bitsame(X, Y) = all(i -> reinterpret(UInt64, X[i]) === reinterpret(UInt64, Y[i]), eachindex(X))
        # THIS IS A REGRESSION NET, NOT A WITNESS OF THE MECHANISM, and the difference is stated because
        # the stronger claim is the one a reader will assume. The side-R entry carries no size floor:
        # every path a band takes receives B's undivided row count, so a band and the unsplit call key
        # `_use_unpacked` on the same extent. The ROUTES provably diverge without that — at m = 2048,
        # k = 256 the flat loop's off-diagonal gemm has `m` = B's rows, and
        #
        #     _use_unpacked(2048, …) = false    the unsplit call takes the BLOCKED path
        #     _use_unpacked( 336, …) = true     a band takes the UNPACKED path
        #
        # because 2048 is above `_GEMM_UNPACK_MAX` and a 336-row band is below it.
        #
        # THE BITS DO NOT FOLLOW, THOUGH, AND THAT WAS MEASURED RATHER THAN ASSUMED. With the token
        # hand-off deliberately broken, 144 armed shapes — m in 512..4096, k in 64..1536, both
        # triangles, both transposes, every worker count 2..6 — agree bit for bit with the serial call.
        # So on this microarchitecture the two routes compute the same bits here: `_gemm_accR!` passes
        # alpha = beta = 1, which makes alpha placement and beta handling no-ops, and the inner k stays
        # at or under `_KC` so neither route chunks the reduction. No positive control for the token
        # exists on this box. It is kept because making the routes agree is the invariant req#11 asks
        # for, not because a divergence was reproduced — and a reader must not be told otherwise.
        #
        # What this item DOES certify is that a worker ran and the answer did not move.
        m, k = 2048, 256
        nws = map(2:nthreads()) do nt
            P.set_num_threads(nt)
            P._trsm_workers_r(k, m, Float64)
        end
        @test maximum(nws) > 1
        # LIVENESS, and it reads the driver rather than the admission predicate. Without it, "every
        # thread count agrees" would be satisfied by a build where nothing threaded at all, which is how
        # this class of item goes quiet.
        #
        # THE WITNESS IS `p.gen`, NOT THE SHARED-POOL SLOT COUNT. `_gpack_shared_pool` only ever grows
        # and is process-wide, so "it grew across this call" holds only while nothing earlier in the
        # process has already grown it to the worker count — it is a statement about test order, not
        # about this call. `p.gen` is bumped once per dispatched job by the driver and is monotonic per
        # call, so it answers the same question from any starting state.
        #
        # THE POOL IS ONLY THE THREADED PATH WHERE THE PACK DRIVER OWNS THE CALL. A host whose matrix
        # coprocessor takes this shape never reaches `_trmmr_prefit!`, so the slot count stays at zero
        # and an unguarded assertion there asserts the ABSENCE of that coprocessor instead of liveness
        # — measured on an M6 at this shape: slots 0 with the coprocessor entry live, 12 with it
        # cleared. The guard therefore asks `_trmmr_sme_owns`, which is the predicate the arming site
        # itself consults, rather than a proxy for it: a guard that is not the code's own question can
        # disagree with the code. The bit-identity assertions below are NOT guarded — they must hold on
        # every route, which is the invariant req#11 actually asks for.
        Aw = triu(randn(k, k)) + k * I
        P.set_num_threads(maximum(2:nthreads()))
        Bw2 = randn(m, k)
        gen0 = @atomic P._gemm_pool(Float64).gen
        P.trmm!(Bw2, Aw; side = 'R', uplo = 'U')
        gen1 = @atomic P._gemm_pool(Float64).gen
        if P._trmmr_sme_owns(Float64, k, m, Aw, Bw2)
            @test_skip "coprocessor owns this shape — the pack driver is not the threaded path here"
        else
            @test gen1 != gen0
        end
        for up in ('L', 'U'), tr in ('N', 'T'), dg in ('N', 'U')
            G = randn(k, k)
            A = (up == 'U' ? triu(G) : tril(G)) + k * I
            B0 = randn(m, k)
            P.set_num_threads(1)
            r = copy(B0); P.trmm!(r, A; side = 'R', uplo = up, transA = tr, diag = dg, alpha = L3Alpha.ALPHA)
            for nt in 2:nthreads()
                P.set_num_threads(nt)
                g = copy(B0); P.trmm!(g, A; side = 'R', uplo = up, transA = tr, diag = dg, alpha = L3Alpha.ALPHA)
                @test bitsame(g, r)
            end
        end
        P.set_num_threads(1)
    end
end

# A side-R worker is handed a ROW BAND of B and routes from `nroute`, the whole problem's row count,
# so it takes the algorithm the unsplit solve takes. Bands round to `_MR·W`, which is FINER than the
# `_SME_MR` modulus the SME recursion asks for, so a band's own height can fail that modulus where
# the unsplit height passes it — at m=2048 with three workers the bands are 680/684/684. A band
# routing on its own height takes the fused leaf while the unsplit call recurses, and leaf and
# recursion sum in a different order, so the result would depend on the worker count.
#
# THE WORKER COUNT, NOT A RAGGED `m`, IS WHAT REACHES THIS: every band is a whole `_MR·W` block, and
# only some worker counts make them whole `_SME_MR` blocks as well. `k` must be at least 64, because
# `_sme_tile_ok` needs `min(m, k÷2) ≥ 2·_SME_MR` before the recursion is eligible at all.
#
# WHAT THIS ITEM DOES NOT COVER, so that a green is not read as covering it. Two further hazards on
# this path have items of their own below. One is a band whose OWN height falls under the
# `2·_SME_MR` floor `_sme_tile_ok` opens with, which `m = 2048` here never approaches — its narrowest
# band at twelve workers is 168 rows. The other is that same predicate answering differently for a
# band than for the undivided height with BOTH operands above that floor, through its modulus clause
# rather than its floor; `m = 2048` is a whole `_SME_MR` block and so are its bands at every count
# here, so this shape cannot reach it.
@testitem "trsm side-R: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    m, k = 2048, 64
    if nthreads() < 2
        @test_skip "needs ≥2 julia threads"
    else
        bitsame(X, Y) = all(i -> reinterpret(UInt64, X[i]) === reinterpret(UInt64, Y[i]), eachindex(X))
        # Liveness first: the band split has to be armed at this shape or the comparison is vacuous.
        # Then the hazard itself — a worker count whose bands are NOT whole `_SME_MR` blocks while the
        # unsplit height is.
        #
        # THE SKIP BELOW DOES NOT SHORT-CIRCUIT, deliberately: the comparison loop is a valid req#11
        # check wherever it runs, so it runs even on a box that cannot reach the SME hazard. The cost
        # is that a green alone does not say the SME route was exercised — on x86, where `_SME_F64` is
        # false, this item records one skip AND a pass for every comparison. Read the skip, not the
        # count.
        nws = map(2:nthreads()) do nt
            P.set_num_threads(nt)
            P._trsm_workers_r(k, m, Float64)
        end
        bandlens(nw) = (P._trsm_rchunk(m, nw, i, Float64)[2] for i in 1:nw)
        ragged = any(nw -> nw > 1 && any(l -> l % P._SME_MR != 0, bandlens(nw)), nws)
        @test maximum(nws) > 1
        @test m % P._SME_MR == 0
        if !(ragged && P._SME_F64)
            @test_skip "the SME band hazard is unreachable here, so the passes below do not cover \
                it: no worker count splits m=$m into a band that is not a whole _SME_MR block, or \
                f64 SME is off (_SME_F64 = $(P._SME_F64))"
        end
        for (up, tr) in (('L', 'N'), ('L', 'T'), ('U', 'N'), ('U', 'T'))
            G = randn(k, k)
            A = (up == 'U' ? triu(G) : tril(G)) + k * I
            B0 = randn(m, k)
            P.set_num_threads(1)
            r = copy(B0); P.trsm!(r, A; side = 'R', uplo = up, transA = tr)
            for nt in 2:nthreads()
                P.set_num_threads(nt)
                g = copy(B0); P.trsm!(g, A; side = 'R', uplo = up, transA = tr)
                @test bitsame(g, r)
            end
        end
        P.set_num_threads(1)
    end
end

# THE SIDE-R WORKER CAP IS A SPEED MEASURE, NOT A REPRODUCIBILITY ONE, and this item is its contract
# check. A band narrower than the kernel's tile still reaches the coprocessor — the macrokernel pads
# rows to `cld(mce, MR) * MR` and takes a partial last tile — so a 4-row band does 16 rows of work,
# and twelve such bands multiply that waste across one coprocessor. `_trsmr_sme_nw` caps the pool at
# the largest count whose every band clears `2·_SME_MR`, and only when the sub-gemm would reach the
# coprocessor at all — asked of `_sme_eligible` itself rather than restated, so the rule
# `_trmmr_sme_owns` already follows.
#
# BIT-IDENTITY AT THESE SHAPES IS NOT THIS CAP'S DOING, and a green here must not be read as
# establishing it. `_sme_tile_ok` is resolved from the route token on every axis, so a split cannot
# change the tile decision whatever the cap does. A cap CANNOT deliver that invariant in any case:
# bands of 36, 40 and 44 rows all clear `2·_SME_MR` and still answer differently from an undivided
# height through the modulus clause, so a cap keyed on the floor admits exactly those splits. The
# sweep below is a regression net; the witness for the invariant is the item after this one.
#
# WHAT THIS ITEM ALONE ESTABLISHES is the cap's own contract: that it BINDS at these row counts, and
# that every band it admits clears the tile width. The uncapped count is asserted to exceed the
# capped one, or the contract would be untested. Two workers cannot reach it at any of these row
# counts, hence the three-thread floor: at m=64 two bands are 32 rows each, exactly the tile width.
# `k = 512` so the predicate is satisfied at the undivided shape and at every recursion level above
# the base.
@testitem "trsm side-R: the worker cap keeps every band at the SME tile width" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    k = 512
    if nthreads() < 3
        @test_skip "needs >= 3 julia threads: at two workers every band here is already at or above \
            2*_SME_MR, so the cap cannot bind and its contract would go untested"
    elseif !P._SME_F64 || P._SME_ENTRY[] === C_NULL
        @test_skip "f64 SME is off here (_SME_F64 = $(P._SME_F64)), so no band ever reaches the \
            coprocessor, the cap has nothing to keep off it, and its contract would go untested"
    else
        bitsame(X, Y) = reinterpret(UInt8, vec(X)) == reinterpret(UInt8, vec(Y))
        bound = Ref(false)
        for m in (64, 128, 256)
            B0 = randn(m, k)
            for (up, tr) in (('L', 'N'), ('L', 'T'), ('U', 'N'), ('U', 'T'))
                G = randn(k, k)
                A = (up == 'U' ? triu(G) : tril(G)) + k * I
                P.set_num_threads(nthreads())
                nwun = P._trsm_workers_r(k, m, Float64)
                nwcap = P._trsmr_sme_nw(Float64, nwun, k, m, A, B0, tr == 'C')
                bound[] |= nwcap < nwun
                @test all(P._trsm_rchunk(m, nwcap, i, Float64)[2] >= 2 * P._SME_MR for i in 1:nwcap)
                P.set_num_threads(1)
                r = copy(B0); P.trsm!(r, A; side = 'R', uplo = up, transA = tr)
                for nt in 2:nthreads()
                    P.set_num_threads(nt)
                    g = copy(B0); P.trsm!(g, A; side = 'R', uplo = up, transA = tr)
                    @test bitsame(g, r)
                end
            end
        end
        @test bound[]
        # A CONJUGATED SIDE-R SOLVE MUST NOT BE CAPPED. `_sme_eligible` declines a conjugated
        # operand, so the sub-gemm takes NEON at every band width, and spending worker counts there
        # buys nothing. The entry admits `transA = 'C'` on a real B, so this state is reachable.
        # Bit-identity across thread counts still has to hold on that route, which is why the sweep
        # below runs as well; it is not compared against the `'T'` result, which may take the
        # coprocessor and therefore different arithmetic.
        for m in (64, 128, 256), up in ('L', 'U')
            B0 = randn(m, k)
            G = randn(k, k)
            A = (up == 'U' ? triu(G) : tril(G)) + k * I
            P.set_num_threads(nthreads())
            nwun = P._trsm_workers_r(k, m, Float64)
            @test P._trsmr_sme_nw(Float64, nwun, k, m, A, B0, true) == nwun
            P.set_num_threads(1)
            r = copy(B0); P.trsm!(r, A; side = 'R', uplo = up, transA = 'C')
            for nt in 2:nthreads()
                P.set_num_threads(nt)
                g = copy(B0); P.trsm!(g, A; side = 'R', uplo = up, transA = 'C')
                @test bitsame(g, r)
            end
        end
        P.set_num_threads(1)
    end
end

# THE TILE DECISION MUST NOT DEPEND ON THE ROW SPLIT, and `_sme_tile_ok` is the one route predicate
# that can break that rule with no operand anywhere near its minimum. It opens on
# `min(m, n) >= 2·_SME_MR`, then takes two moduli, then falls back on `max(m, n) >= _SME_MIN_EXACT` —
# so a band whose height clears the floor can still answer differently from the undivided height
# through the modulus clause alone. At `m = 80` with two workers the bands are 40 and 40:
# `_sme_tile_ok(80, 32)` is true because both operands are whole `_SME_MR` blocks, while
# `_sme_tile_ok(40, 32)` is false because 40 is not one and `max(40, 32)` is under `_SME_MIN_EXACT`.
# The SME macrokernel preloads C into ZA and accumulates on top; the vector path sums from zero and
# stores `fma(β, C, α·acc)`. The two cannot agree bitwise, so the decision has to be taken on the
# undivided pair, which is what the route token's named slots are for: side R fills the `m` slot, so
# `_rt_m` is the whole problem's row count and `_rt_n` is the off-diagonal product's own width.
#
# THE LIVENESS WITNESS DEMANDS BOTH `min` OPERANDS ABOVE THE FLOOR, and that is the point of it. A
# witness that merely found a narrow band would also be satisfied by capping the worker count until
# every band clears `2·_SME_MR` — and such a cap leaves exactly these shapes split, because 40 and 44
# already clear it, so the divergence survives the cap. Requiring the answer-difference with `min`
# satisfied on BOTH sides is what ties the item to the predicate's operands rather than to band size,
# and what stops it going quiet if a cap is ever reintroduced.
#
# `k = 128` so the off-diagonal widths are 64 and 32: 32 is the narrow one that separates the two
# answers, and it is reachable because it is `_trsplit` of a level still above `_trsm_base()`. Both
# diagonals are swept — a non-unit diagonal reaches the fused leaf and a unit one must recurse, and
# the band split is above both, so neither is a control here.
@testitem "trsm side-R: the SME tile decision does not depend on the row split" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    k = 128
    # Widths of the off-diagonal products one side-R solve issues: the recursion halves `k` and
    # updates across the split until a level fits the base.
    offwidths(kk) = (
        ws = Int[]; q = kk;
        while q > P._trsm_base()
            h = P._trsplit(q); push!(ws, h); q -= h
        end; ws
    )
    bandlens(m, nw) = (P._trsm_rchunk(m, nw, i, Float64)[2] for i in 1:nw)
    if nthreads() < 2
        @test_skip "needs >= 2 julia threads: with no pool the rows are never split, so the \
            comparisons would prove nothing"
    elseif !P._SME_F64 || P._SME_ENTRY[] === C_NULL
        @test_skip "f64 SME is off here (_SME_F64 = $(P._SME_F64)), so no tile decision can differ \
            between a band and the undivided height and the comparisons would prove nothing"
    else
        bitsame(X, Y) = reinterpret(UInt8, vec(X)) == reinterpret(UInt8, vec(Y))
        ws = offwidths(k)
        @test !isempty(ws)
        # `_trsm_workers_r` reads the LIVE pool size, so a sweep that forgets to set it reports no
        # split at every shape and the difference count comes back zero — which reads exactly like a
        # proof that none exists. The arming counter is what separates the two.
        armed, differing = Ref(0), Ref(0)
        for m in (80, 128), nt in 2:nthreads()
            P.set_num_threads(nt)
            nw = P._trsm_workers_r(k, m, Float64)
            nw > 1 || continue
            armed[] += 1
            for b in bandlens(m, nw), w in ws
                P._sme_tile_ok(m, w) == P._sme_tile_ok(b, w) && continue
                min(b, w) >= 2 * P._SME_MR && (differing[] += 1)
            end
        end
        P.set_num_threads(1)
        @test armed[] > 0
        @test differing[] > 0
        for m in (80, 128)
            B0 = randn(m, k)
            for (up, tr) in (('L', 'N'), ('L', 'T'), ('U', 'N'), ('U', 'T')), dg in ('N', 'U')
                G = randn(k, k)
                A = (up == 'U' ? triu(G) : tril(G)) + k * I
                P.set_num_threads(1)
                r = copy(B0); P.trsm!(r, A; side = 'R', uplo = up, transA = tr, diag = dg)
                for nt in 2:nthreads()
                    P.set_num_threads(nt)
                    g = copy(B0); P.trsm!(g, A; side = 'R', uplo = up, transA = tr, diag = dg)
                    @test bitsame(g, r)
                end
            end
        end
        P.set_num_threads(1)
    end
end

@testitem "symm: the real symmetric fill copies the stored triangle exactly, at any size and stride" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    Random.seed!(0x5f11)
    for T in (Float64, Float32), n in (1, 7, 32, 33, 40, 67, 100, 129, 200), up in (true, false), pad in (0, 3)
        Ap = randn(T, n + pad, n); A = view(Ap, 1:n, 1:n)
        want = [(up ? i <= j : i >= j) ? A[i, j] : A[j, i] for i in 1:n, j in 1:n]
        D = fill(T(NaN), n + 2, n + 1); Ad = view(D, 1:n, 1:n)
        P._symm_materialize!(Ad, up, false, A, n)
        @test Ad == want
        @test all(isnan, D[(n + 1):end, :]) && all(isnan, D[:, n + 1])
    end
end

# Regression: the complex `hemm!` PACKED path copied the Hermitian diagonal's imaginary part verbatim
# into the packed panel. Reference zhemm never READS imag(A[i,i]) — the Hermitian convention says it is
# zero — so a caller may legitimately leave anything there, and LinearAlgebra's own `Hermitian` wrapper
# does exactly that. PureBLAS then disagreed with OpenBLAS by ~2-4.5e-2.
#
# Two things made this survive: it needs junk in the diagonal's imaginary part (a matrix built as
# `(A + A')/2` has an exactly-real diagonal and cannot expose it), AND n above the packing crossover —
# n <= 32 takes the unpacked route and was always correct. `hemv!` and `_symm_materialize!` both already
# realified, so `hemm!` was the odd one out; found by an adversarial review, not by the suite.
@testitem "hemm! ignores the Hermitian diagonal's imaginary part (packed path, vs OpenBLAS)" begin
    using PureBLAS, LinearAlgebra
    for T in (ComplexF64, ComplexF32), side in ('L', 'R'), uplo in ('L', 'U'), n in (8, 16, 33, 64, 128)
        nrhs = 3
        A = randn(T, n, n); A = (A + A') / 2
        for i in 1:n
            A[i, i] += T(0, 0.5)          # junk the convention says must be ignored
        end
        B = side == 'L' ? randn(T, n, nrhs) : randn(T, nrhs, n)
        pb = zeros(T, size(B))
        PureBLAS.hemm!(pb, A, B; side = side, uplo = uplo, alpha = one(T), beta = zero(T))
        ob = zeros(T, size(B))
        BLAS.hemm!(side, uplo, one(T), A, B, zero(T), ob)
        @test isapprox(pb, ob; rtol = T === ComplexF32 ? 1.0f-4 : 1.0e-12)
    end
end

# The packed hemm reads a panel straight from the stored triangle when the panel lies inside it. A
# panel whose last row (upper) or first row (lower) sits on the diagonal element of the k-block's first
# column must NOT take that direct read, because it would keep the diagonal's imaginary part. That
# happens for every n = j*KC + 1: the final k-block is one column wide and its single entry is a diagonal
# element. Odd junk in imag(A[i,i]) exposes it.
@testitem "hemm! ignores diagonal imaginary part at n = j*KC + 1 (vs OpenBLAS)" begin
    using PureBLAS, LinearAlgebra
    kc = PureBLAS._CKC
    for T in (ComplexF64, ComplexF32), uplo in ('L', 'U'), n in (kc, kc + 1, 2kc + 1)
        A = randn(T, n, n)
        for i in 1:n
            A[i, i] += T(0, 0.5)
        end
        B = randn(T, n, 3)
        pb = zeros(T, size(B)); ob = zeros(T, size(B))
        PureBLAS.hemm!(pb, A, B; side = 'L', uplo, alpha = one(T), beta = zero(T))
        BLAS.hemm!('L', uplo, one(T), A, B, zero(T), ob)
        @test isapprox(pb, ob; rtol = T === ComplexF32 ? 1.0f-4 : 1.0e-12)
    end
end

@testitem "trsm side-R tile solver: shapes, unreferenced triangle, row splits" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    bits(X) = reinterpret.(UInt64, X)
    # The solver is called directly, so that the tile shapes of every register file run on every machine.
    # k covers ragged columns (k % NR) and a triangle narrower than one tile;
    # m covers full tiles and masked ones of 1 to 3 vectors.
    solve!(B, A, tr, unit, w, nr) = P._trsmr_tiles!(tr, unit, A, B, Val(w), Val(nr))
    for (w, nr) in ((8, 8), (4, 4), (2, 8)), tr in (false, true), unit in (false, true)
        for k in (1, nr - 1, nr, 2nr + 3, 133), m in (1, w, 2w + 1, 3w, 7w - 1)
            G = randn(k, k) ./ k + 2I
            T = tr ? (unit ? UnitLowerTriangular(G) : LowerTriangular(G)) : (unit ? UnitUpperTriangular(G) : UpperTriangular(G))
            # What the solver must not read holds NaN: the other triangle, and the diagonal if it is 1.
            A = fill(NaN, k + 3, k)
            for j in 1:k, i in 1:k
                (tr ? i >= j : i <= j) && !(unit && i == j) && (A[i, j] = G[i, j])
            end
            parent = randn(m + 5, k); B0 = parent[3:(m + 2), :]; keep = copy(parent)
            B = view(parent, 3:(m + 2), :)
            solve!(B, view(A, 1:k, :), tr, unit, w, nr)
            R = tr ? B0 / transpose(T) : B0 / T
            @test norm(B - R) <= 1.0e-13 * k * norm(R)
            @test parent[[1, 2, m + 3, m + 4, m + 5], :] == keep[[1, 2, m + 3, m + 4, m + 5], :]
            for cut in unique((1, m ÷ 2, m - 1))
                0 < cut < m || continue
                C = copy(B0)
                solve!(view(C, 1:cut, :), view(A, 1:k, :), tr, unit, w, nr)
                solve!(view(C, (cut + 1):m, :), view(A, 1:k, :), tr, unit, w, nr)
                @test bits(C) == bits(B)
            end
        end
    end
    # More rows than one L2 row block, and the public entry at a routed shape.
    k = 300; m = 3 * (P._L2_BYTES ÷ 2) ÷ (8 * k) + 1; m = min(m, 6000)
    A = triu(randn(k, k)) ./ k + 2I; B0 = randn(m, k); R = B0 / UpperTriangular(A)
    @test norm(solve!(copy(B0), A, false, false, 8, 8) - R) <= 1.0e-11 * norm(R)
    f(B, A) = P.trsm!(B, A; side = 'R', uplo = 'U')
    @test norm(f(copy(B0), A) - R) <= 1.0e-11 * norm(R)
    B = copy(B0); f(B, A)
    @test @allocated(f(B, A)) == 0
    # Worker counts split the rows of B; the split must not change a bit.
    P.set_num_threads(1); r = f(copy(B0), A)
    for nt in 2:Threads.nthreads()
        P.set_num_threads(nt)
        @test bits(f(copy(B0), A)) == bits(r)
    end
    P.set_num_threads(1)
end

@testitem "trmm and trsm at small orders never use the other triangle" begin
    using LinearAlgebra
    P = PureBLAS
    for T in (Float64, Float32), k in vcat(1:18, 23:25, 31:34, 47:49), up in (true, false), unit in (false, true)
        A0 = randn(T, k, k) ./ T(k) + T(2) * I
        tri = up ? (unit ? UnitUpperTriangular(A0) : UpperTriangular(A0)) : (unit ? UnitLowerTriangular(A0) : LowerTriangular(A0))
        R = Matrix(tri)
        A = copy(A0)
        for j in 1:k, i in 1:k
            ((up ? i > j : i < j) || (unit && i == j)) && (A[i, j] = T(NaN))
        end
        uplo = up ? 'U' : 'L'; diag = unit ? 'U' : 'N'; tol = 64 * k * eps(T)
        for (m, n) in ((k, k), (k, 3), (k, 21))
            B0 = randn(T, m, n)
            @test norm(P.trmm!(copy(B0), A; side = 'L', uplo, diag) - R * B0) <= tol * norm(B0) * norm(R)
            @test norm(P.trmm!(copy(B0), A; side = 'L', uplo, diag, transA = 'T') - R' * B0) <= tol * norm(B0) * norm(R)
            @test norm(R * P.trsm!(copy(B0), A; side = 'L', uplo, diag) - B0) <= tol * norm(B0) * cond(R)
            C0 = randn(T, n, m)
            @test norm(P.trmm!(copy(C0), A; side = 'R', uplo, diag) - C0 * R) <= tol * norm(C0) * norm(R)
            @test norm(P.trmm!(copy(C0), A; side = 'R', uplo, diag, transA = 'T') - C0 * R') <= tol * norm(C0) * norm(R)
            @test norm(R' * P.trsm!(copy(B0), A; side = 'L', uplo, diag, transA = 'T') - B0) <= tol * norm(B0) * cond(R)
            @test norm(P.trsm!(copy(C0), A; side = 'R', uplo, diag) * R - C0) <= tol * norm(C0) * cond(R)
        end
    end
end
