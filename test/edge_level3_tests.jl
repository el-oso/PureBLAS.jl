# Edge cases of the level-3 routines other than gemm: trmm, trsm, syrk, herk, syr2k, her2k, symm, hemm.
#
# Every item compares against a naive dense reference built here from the definition of the routine, on
# operands the fast paths cannot take as they are: row-stepped views, lazy wrappers, mixed element types,
# empty shapes, exact-zero scalars with NaN operands, and dual numbers with zero values. Sizes sit on
# both sides of the small-matrix and blocked routes.

@testmodule L3Edge begin
    using LinearAlgebra

    opm(M, t) = t == 'N' ? M : t == 'T' ? transpose(M) : adjoint(M)
    stored(uplo, i, j) = uplo == 'U' ? i <= j : i >= j

    # The triangular matrix a routine sees: the `uplo` triangle of A, with a unit diagonal for diag 'U'.
    function trimat(A, uplo, diag, ::Type{T}) where {T}
        M = convert(Matrix{T}, uplo == 'U' ? triu(collect(A)) : tril(collect(A)))
        if diag == 'U'
            for i in axes(M, 1)
                M[i, i] = one(T)
            end
        end
        return M
    end
    function trmm_ref(B, A, side, uplo, t, diag, α)
        Bd = collect(B)
        M = Matrix(opm(trimat(A, uplo, diag, promote_type(eltype(A), eltype(Bd))), t))
        return α * (side == 'L' ? M * Bd : Bd * M)
    end
    function trsm_ref(B, A, side, uplo, t, diag, α)
        Bd = collect(B)
        M = Matrix(opm(trimat(A, uplo, diag, promote_type(eltype(A), eltype(Bd))), t))
        Tw = ((uplo == 'U') == (t == 'N')) ? UpperTriangular(M) : LowerTriangular(M)
        return α * (side == 'L' ? Tw \ Bd : Bd / Tw)
    end

    # A copy of C whose `uplo` triangle is replaced by that of F (real diagonal for a Hermitian update).
    function merge_tri(C, F, uplo, herm)
        R = collect(C)
        for j in axes(R, 2), i in axes(R, 1)
            if stored(uplo, i, j)
                R[i, j] = (herm && i == j) ? real(F[i, j]) : F[i, j]
            end
        end
        return R
    end
    rkop(A, t, herm) = t == 'N' ? collect(A) : (herm ? Matrix(adjoint(collect(A))) : Matrix(transpose(collect(A))))
    function rk_ref(C, A, uplo, t, α, β, herm)
        # In the output precision: a Float32 product would not be a reference for a Float64 C.
        X = Matrix{promote_type(eltype(A), eltype(C))}(rkop(A, t, herm))
        F = α * (herm ? X * X' : X * transpose(X)) + β * collect(C)
        return merge_tri(C, F, uplo, herm)
    end
    function r2k_ref(C, A, B, uplo, t, α, β, herm)
        X = rkop(A, t, herm); Y = rkop(B, t, herm)
        F = herm ? α * (X * Y') + conj(α) * (Y * X') + β * collect(C) :
            α * (X * transpose(Y) + Y * transpose(X)) + β * collect(C)
        return merge_tri(C, F, uplo, herm)
    end

    # The full symmetric or Hermitian matrix that the `uplo` triangle of A stands for.
    function symfull(A, uplo, herm)
        M = collect(A); S = similar(M)
        for j in axes(M, 2), i in axes(M, 1)
            S[i, j] = stored(uplo, i, j) ? M[i, j] : (herm ? conj(M[j, i]) : M[j, i])
        end
        if herm
            for i in axes(S, 1)
                S[i, i] = real(S[i, i])
            end
        end
        return S
    end
    function symm_ref(C, A, B, side, uplo, α, β, herm)
        S = symfull(A, uplo, herm); Bd = collect(B)
        return α * (side == 'L' ? S * Bd : Bd * S) + β * collect(C)
    end

    near(got, want) = norm(collect(got) - want) <= sqrt(eps(real(eltype(got)))) * (norm(want) + 1)

    # A view with row stride 2 that holds M. The parent's other rows hold a sentinel.
    function stepped(M)
        P = fill(eltype(M)(7), 2 * size(M, 1), size(M, 2))
        V = view(P, 1:2:(2 * size(M, 1)), :)
        V .= M
        return V, P
    end
    untouched(P) = all(==(eltype(P)(7)), view(P, 2:2:size(P, 1), :))

    triangular(T, k) = randn(T, k, k) ./ T(4k) + T(2) * I       # full matrix, well conditioned in either triangle
    function realdiag!(C)
        for i in axes(C, 1)
            C[i, i] = real(C[i, i])
        end
        return C
    end
end

@testitem "edge L3: trmm!/trsm! read a row-stepped or lazy A correctly" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    for T in (Float64, Float32, ComplexF64, ComplexF32), k in (3, 8, 32, 70)
        A0 = L3Edge.triangular(T, k)
        Av, Ap = L3Edge.stepped(A0)
        Al = transpose(collect(transpose(A0)))                 # lazy wrapper whose elements are A0's
        @test !PureBLAS._strided1(Av) && !PureBLAS._strided1(Al)
        α = T(0.7)
        for side in ('L', 'R'), uplo in ('U', 'L'), tA in ('N', 'T', 'C'), diag in ('N', 'U')
            B0 = side == 'L' ? randn(T, k, 5) : randn(T, 5, k)
            for A in (Av, Al)
                B = copy(B0); PureBLAS.trmm!(B, A; side, uplo, transA = tA, diag, alpha = α)
                @test L3Edge.near(B, L3Edge.trmm_ref(B0, A0, side, uplo, tA, diag, α))
                B = copy(B0); PureBLAS.trsm!(B, A; side, uplo, transA = tA, diag, alpha = α)
                @test L3Edge.near(B, L3Edge.trsm_ref(B0, A0, side, uplo, tA, diag, α))
            end
        end
        @test collect(Av) == A0 && L3Edge.untouched(Ap)       # A is read only
    end
end

@testitem "edge L3: trmm!/trsm! write a row-stepped B and nothing outside it" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    for T in (Float64, Float32, ComplexF64, ComplexF32), (k, n) in ((4, 3), (40, 9), (70, 70)),
            side in ('L', 'R'), uplo in ('U', 'L'), tA in ('N', 'C')
        A = L3Edge.triangular(T, k)
        B0 = side == 'L' ? randn(T, k, n) : randn(T, n, k)
        α = T(1.3)
        Bv, Bp = L3Edge.stepped(B0)
        PureBLAS.trmm!(Bv, A; side, uplo, transA = tA, alpha = α)
        @test L3Edge.near(Bv, L3Edge.trmm_ref(B0, A, side, uplo, tA, 'N', α))
        @test L3Edge.untouched(Bp)
        Bv, Bp = L3Edge.stepped(B0)
        PureBLAS.trsm!(Bv, A; side, uplo, transA = tA, alpha = α)
        @test L3Edge.near(Bv, L3Edge.trsm_ref(B0, A, side, uplo, tA, 'N', α))
        @test L3Edge.untouched(Bp)
    end
end

@testitem "edge L3: trmm!/trsm! with mixed element types promote or throw" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    for (TA, TB) in ((Float32, Float64), (Float64, ComplexF64), (ComplexF32, ComplexF64), (Float32, ComplexF32)),
            k in (4, 8, 40, 70), side in ('L', 'R'), uplo in ('U', 'L'), tA in ('N', 'C')
        A = L3Edge.triangular(TA, k)
        B0 = side == 'L' ? randn(TB, k, 6) : randn(TB, 6, k)
        α = TB(0.9)
        B = copy(B0); PureBLAS.trmm!(B, A; side, uplo, transA = tA, alpha = α)
        @test L3Edge.near(B, L3Edge.trmm_ref(B0, A, side, uplo, tA, 'N', α))
        B = copy(B0); PureBLAS.trsm!(B, A; side, uplo, transA = tA, alpha = α)
        @test L3Edge.near(B, L3Edge.trsm_ref(B0, A, side, uplo, tA, 'N', α))
    end
    # B cannot hold the result: an error, not a narrowing.
    for f in (PureBLAS.trmm!, PureBLAS.trsm!), (TA, TB) in ((ComplexF64, Float64), (Float64, Float32))
        @test_throws ArgumentError f(randn(TB, 5, 5), L3Edge.triangular(TA, 5))
        @test_throws "cannot be represented" f(randn(TB, 5, 5), L3Edge.triangular(TA, 5))
    end
end

@testitem "edge L3: trmm!/trsm! with alpha exactly zero reference neither A nor B" begin
    using PureBLAS
    for T in (Float64, Float32, ComplexF64), k in (8, 40), nrhs in (1, 4, 9), side in ('L', 'R')
        A = fill(T(NaN), k, k)
        B = side == 'L' ? fill(T(NaN), k, nrhs) : fill(T(NaN), nrhs, k)
        @test all(iszero, PureBLAS.trsm!(copy(B), A; side, alpha = zero(T)))
        @test all(iszero, PureBLAS.trmm!(copy(B), A; side, alpha = zero(T)))
        @test all(iszero, PureBLAS.trsm!(copy(B), A; side, alpha = false))
    end
    # empty shapes return at once
    @test size(PureBLAS.trsm!(zeros(0, 3), zeros(0, 0))) == (0, 3)
    @test size(PureBLAS.trmm!(zeros(3, 0), zeros(3, 3))) == (3, 0)
    @test size(PureBLAS.trsm!(zeros(3, 0), zeros(0, 0); side = 'R')) == (3, 0)
end

@testitem "edge L3: option characters accept either case and reject anything else" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    A = L3Edge.triangular(Float64, 6); B0 = randn(6, 6)
    for f in (PureBLAS.trmm!, PureBLAS.trsm!)
        @test f(copy(B0), A; side = 'r', uplo = 'l', transA = 't', diag = 'u', alpha = 0.5) ==
            f(copy(B0), A; side = 'R', uplo = 'L', transA = 'T', diag = 'U', alpha = 0.5)
        @test f(copy(B0), A; transA = 'c') == f(copy(B0), A; transA = 'C')
        @test_throws ArgumentError f(copy(B0), A; side = 'X')
        @test_throws ArgumentError f(copy(B0), A; uplo = 'X')
        @test_throws ArgumentError f(copy(B0), A; transA = 'X')
        @test_throws ArgumentError f(copy(B0), A; diag = 'X')
        @test_throws "uplo must be 'U' or 'L'" f(copy(B0), A; uplo = 'X')
    end
    S = randn(6, 6); C0 = randn(6, 6)
    for f in (PureBLAS.symm!, PureBLAS.hemm!)
        @test f(copy(C0), S, B0; side = 'r', uplo = 'l') == f(copy(C0), S, B0; side = 'R', uplo = 'L')
        @test_throws ArgumentError f(copy(C0), S, B0; side = 'X')
        @test_throws ArgumentError f(copy(C0), S, B0; uplo = 'X')
    end
    R = randn(6, 4); Rt = randn(4, 6); Q = randn(6, 4); Qt = randn(4, 6)
    Rc = randn(ComplexF64, 6, 4); Cc = randn(ComplexF64, 6, 6)
    # real: 'C' and 'T' are the same operation
    @test PureBLAS.syrk!(copy(C0), Rt; uplo = 'l', trans = 't') == PureBLAS.syrk!(copy(C0), Rt; uplo = 'L', trans = 'T')
    @test PureBLAS.syrk!(copy(C0), Rt; trans = 'C') == PureBLAS.syrk!(copy(C0), Rt; trans = 'T')
    @test PureBLAS.herk!(copy(C0), Rt; uplo = 'l', trans = 'c') == PureBLAS.herk!(copy(C0), Rt; uplo = 'L', trans = 'C')
    @test PureBLAS.herk!(copy(C0), Rt; trans = 'T') == PureBLAS.herk!(copy(C0), Rt; trans = 'C')
    @test PureBLAS.syr2k!(copy(C0), Rt, Qt; uplo = 'l', trans = 'c') == PureBLAS.syr2k!(copy(C0), Rt, Qt; uplo = 'L', trans = 'T')
    @test PureBLAS.her2k!(copy(C0), Rt, Qt; uplo = 'l', trans = 't') == PureBLAS.her2k!(copy(C0), Rt, Qt; uplo = 'L', trans = 'C')
    # complex: syrk/syr2k have no 'C', herk/her2k have no 'T'
    @test_throws ArgumentError PureBLAS.syrk!(copy(Cc), Rc; trans = 'C')
    @test_throws ArgumentError PureBLAS.syr2k!(copy(Cc), Rc, Rc; trans = 'C')
    @test_throws ArgumentError PureBLAS.herk!(copy(Cc), Rc; trans = 'T')
    @test_throws ArgumentError PureBLAS.her2k!(copy(Cc), Rc, Rc; trans = 'T')
    for f in (PureBLAS.syrk!, PureBLAS.herk!)
        @test_throws ArgumentError f(copy(C0), R; uplo = 'X')
        @test_throws ArgumentError f(copy(C0), R; trans = 'X')
    end
    for f in (PureBLAS.syr2k!, PureBLAS.her2k!)
        @test_throws ArgumentError f(copy(C0), R, Q; uplo = 'X')
        @test_throws ArgumentError f(copy(C0), R, Q; trans = 'X')
    end
    # sizes are checked before anything is written
    Cw = copy(C0)
    @test_throws DimensionMismatch PureBLAS.syrk!(Cw, randn(5, 4); beta = 0.0)
    @test_throws DimensionMismatch PureBLAS.syr2k!(Cw, R, randn(6, 3); beta = 0.0)
    @test_throws DimensionMismatch PureBLAS.symm!(Cw, randn(5, 5), B0; beta = 0.0)
    @test_throws DimensionMismatch PureBLAS.trmm!(Cw, randn(5, 5); alpha = 0.0)
    @test Cw == C0
end

@testitem "edge L3: rank-k updates on row-stepped operands touch only the stored triangle" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    for T in (Float64, Float32, ComplexF64, ComplexF32), (n, k) in ((8, 5), (8, 8), (40, 40), (100, 7), (200, 24)),
            uplo in ('U', 'L'), tr in (false, true)
        R = real(T)
        A = tr ? randn(T, k, n) : randn(T, n, k)
        Bm = tr ? randn(T, k, n) : randn(T, n, k)
        C0 = L3Edge.realdiag!(randn(T, n, n))
        α = T <: Complex ? T(0.6, 0.2) : T(0.6); β = T(-1.1)
        αr = R(0.6); βr = R(-1.1)
        ts = tr ? 'T' : 'N'; th = tr ? 'C' : 'N'
        for (sc, sa) in ((true, false), (false, true), (false, false))
            mkC() = sc ? L3Edge.stepped(C0) : (copy(C0), fill(T(7), 2, 1))
            Ax = sa ? L3Edge.stepped(A)[1] : A
            Bx = sa ? L3Edge.stepped(Bm)[1] : Bm

            C, P = mkC(); PureBLAS.syrk!(C, Ax; uplo, trans = ts, alpha = α, beta = β)
            @test L3Edge.near(C, L3Edge.rk_ref(C0, A, uplo, ts, α, β, false)) && L3Edge.untouched(P)
            C, P = mkC(); PureBLAS.herk!(C, Ax; uplo, trans = th, alpha = αr, beta = βr)
            @test L3Edge.near(C, L3Edge.rk_ref(C0, A, uplo, th, αr, βr, true)) && L3Edge.untouched(P)
            # The imaginary part of a stored Hermitian diagonal is ignored on input and zero on output.
            Ci = T <: Complex ? C0 + T(0, 3) * I : C0
            C, P = sc ? L3Edge.stepped(Ci) : (copy(Ci), fill(T(7), 2, 1))
            PureBLAS.herk!(C, Ax; uplo, trans = th, alpha = αr, beta = βr)
            @test L3Edge.near(C, L3Edge.rk_ref(C0, A, uplo, th, αr, βr, true)) && L3Edge.untouched(P)
            C, P = mkC(); PureBLAS.syr2k!(C, Ax, Bx; uplo, trans = ts, alpha = α, beta = β)
            @test L3Edge.near(C, L3Edge.r2k_ref(C0, A, Bm, uplo, ts, α, β, false)) && L3Edge.untouched(P)
            C, P = mkC(); PureBLAS.her2k!(C, Ax, Bx; uplo, trans = th, alpha = α, beta = βr)
            @test L3Edge.near(C, L3Edge.r2k_ref(C0, A, Bm, uplo, th, α, βr, true)) && L3Edge.untouched(P)
        end
    end
end

@testitem "edge L3: rank-k updates with mixed element types promote or throw" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    for (TA, TC) in ((Float64, ComplexF64), (Float32, Float64), (ComplexF32, ComplexF64), (Float32, ComplexF32)),
            (n, k) in ((8, 5), (40, 40), (200, 24)), uplo in ('U', 'L'), tr in (false, true)
        R = real(TC)
        A = tr ? randn(TA, k, n) : randn(TA, n, k)
        Bm = tr ? randn(TC, k, n) : randn(TC, n, k)             # second operand at the output type
        C0 = L3Edge.realdiag!(randn(TC, n, n))
        α = TC(0.6); β = TC(-1.1); αr = R(0.6); βr = R(-1.1)
        ts = tr ? 'T' : 'N'; th = tr ? 'C' : 'N'
        C = PureBLAS.syrk!(copy(C0), A; uplo, trans = ts, alpha = α, beta = β)
        @test L3Edge.near(C, L3Edge.rk_ref(C0, A, uplo, ts, α, β, false))
        C = PureBLAS.herk!(copy(C0), A; uplo, trans = th, alpha = αr, beta = βr)
        @test L3Edge.near(C, L3Edge.rk_ref(C0, A, uplo, th, αr, βr, true))
        C = PureBLAS.syr2k!(copy(C0), A, Bm; uplo, trans = ts, alpha = α, beta = β)
        @test L3Edge.near(C, L3Edge.r2k_ref(C0, A, Bm, uplo, ts, α, β, false))
        C = PureBLAS.her2k!(copy(C0), Bm, A; uplo, trans = th, alpha = α, beta = βr)
        @test L3Edge.near(C, L3Edge.r2k_ref(C0, Bm, A, uplo, th, α, βr, true))
    end
    # C cannot hold the result: an error, not a narrowing.
    Ac = randn(ComplexF64, 6, 4); Ar = randn(6, 4); C = randn(6, 6)
    @test_throws ArgumentError PureBLAS.syrk!(copy(C), Ac)
    @test_throws ArgumentError PureBLAS.herk!(copy(C), Ac)
    @test_throws ArgumentError PureBLAS.syr2k!(copy(C), Ar, Ac)
    @test_throws ArgumentError PureBLAS.her2k!(copy(C), Ac, Ar)
    @test_throws ArgumentError PureBLAS.syrk!(randn(Float32, 6, 6), Ar)
end

@testitem "edge L3: rank-k updates with exact-zero scalars and empty shapes" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    for T in (Float64, ComplexF64), n in (8, 100), uplo in ('U', 'L')
        msk = [L3Edge.stored(uplo, i, j) for i in 1:n, j in 1:n]
        C0 = L3Edge.realdiag!(randn(T, n, n))
        An = fill(T(NaN), n, 6)
        # alpha exactly zero: A is not referenced
        @test PureBLAS.syrk!(copy(C0), An; uplo, alpha = 0, beta = 1) == C0
        @test PureBLAS.herk!(copy(C0), An; uplo, alpha = 0, beta = 1) == C0
        @test PureBLAS.syr2k!(copy(C0), An, An; uplo, alpha = 0, beta = 1) == C0
        @test PureBLAS.her2k!(copy(C0), An, An; uplo, alpha = 0, beta = 1) == C0
        want = L3Edge.merge_tri(C0, 2 * C0, uplo, false)
        @test L3Edge.near(PureBLAS.syrk!(copy(C0), An; uplo, alpha = 0, beta = 2), want)
        @test L3Edge.near(PureBLAS.herk!(copy(C0), An; uplo, alpha = 0, beta = 2), want)
        @test L3Edge.near(PureBLAS.syr2k!(copy(C0), An, An; uplo, alpha = 0, beta = 2), want)
        @test L3Edge.near(PureBLAS.her2k!(copy(C0), An, An; uplo, alpha = 0, beta = 2), want)
        # an operand with no columns: the same as alpha exactly zero
        E = zeros(T, n, 0)
        @test PureBLAS.syrk!(copy(C0), E; uplo, beta = 1) == C0
        @test PureBLAS.herk!(copy(C0), E; uplo, beta = 1) == C0
        @test PureBLAS.syr2k!(copy(C0), E, E; uplo, beta = 1) == C0
        @test PureBLAS.her2k!(copy(C0), E, E; uplo, beta = 1) == C0
        @test all(iszero, PureBLAS.syrk!(copy(C0), E; uplo, beta = 0)[msk])
        # beta exactly zero overwrites: a NaN in the stored triangle of C does not survive, and the
        # other triangle is not written
        A = randn(T, n, 6); Bm = randn(T, n, 6); Cn = fill(T(NaN), n, n); Z = zeros(T, n, n)
        C = PureBLAS.syrk!(copy(Cn), A; uplo, alpha = 1, beta = 0)
        @test L3Edge.near(C[msk], L3Edge.rk_ref(Z, A, uplo, 'N', 1, 0, false)[msk]) && all(isnan, C[.!msk])
        C = PureBLAS.herk!(copy(Cn), A; uplo, alpha = 1, beta = 0)
        @test L3Edge.near(C[msk], L3Edge.rk_ref(Z, A, uplo, 'N', 1, 0, true)[msk]) && all(isnan, C[.!msk])
        C = PureBLAS.syr2k!(copy(Cn), A, Bm; uplo, alpha = 1, beta = 0)
        @test L3Edge.near(C[msk], L3Edge.r2k_ref(Z, A, Bm, uplo, 'N', 1, 0, false)[msk]) && all(isnan, C[.!msk])
        C = PureBLAS.her2k!(copy(Cn), A, Bm; uplo, alpha = 1, beta = 0)
        @test L3Edge.near(C[msk], L3Edge.r2k_ref(Z, A, Bm, uplo, 'N', 1, 0, true)[msk]) && all(isnan, C[.!msk])
    end
    # empty C
    @test size(PureBLAS.syrk!(zeros(0, 0), zeros(0, 3))) == (0, 0)
    @test size(PureBLAS.herk!(zeros(ComplexF64, 0, 0), zeros(ComplexF64, 3, 0); trans = 'C')) == (0, 0)
    @test size(PureBLAS.syr2k!(zeros(0, 0), zeros(0, 3), zeros(0, 3))) == (0, 0)
    @test size(PureBLAS.her2k!(zeros(0, 0), zeros(0, 3), zeros(0, 3))) == (0, 0)
end

@testitem "edge L3: symm!/hemm! with mixed element types, stepped operands and exact-zero alpha" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    for (TA, TB, TC) in (
                (Float64, ComplexF64, ComplexF64), (ComplexF64, Float64, ComplexF64), (Float32, Float64, Float64),
                (Float64, Float32, Float64), (ComplexF32, ComplexF64, ComplexF64), (Float32, ComplexF32, ComplexF32),
            ), (n, m) in ((8, 8), (8, 3), (40, 40), (64, 64), (64, 20)), side in ('L', 'R'), uplo in ('U', 'L')
        ka = side == 'L' ? n : m
        A = randn(TA, ka, ka); B = randn(TB, n, m); C0 = randn(TC, n, m)
        α = TC(0.7); β = TC(-0.4)
        C = PureBLAS.symm!(copy(C0), A, B; side, uplo, alpha = α, beta = β)
        @test L3Edge.near(C, L3Edge.symm_ref(C0, A, B, side, uplo, α, β, false))
        C = PureBLAS.hemm!(copy(C0), A, B; side, uplo, alpha = α, beta = β)
        @test L3Edge.near(C, L3Edge.symm_ref(C0, A, B, side, uplo, α, β, true))
    end
    for T in (Float64, ComplexF64), n in (8, 40, 64), side in ('L', 'R'), uplo in ('U', 'L')
        A = randn(T, n, n); B = randn(T, n, n); C0 = randn(T, n, n)
        α = T(0.7); β = T(-0.4)
        Av = L3Edge.stepped(A)[1]; Bv = L3Edge.stepped(B)[1]
        Cv, Cp = L3Edge.stepped(C0)
        PureBLAS.symm!(Cv, Av, Bv; side, uplo, alpha = α, beta = β)
        @test L3Edge.near(Cv, L3Edge.symm_ref(C0, A, B, side, uplo, α, β, false)) && L3Edge.untouched(Cp)
        Cv, Cp = L3Edge.stepped(C0)
        PureBLAS.hemm!(Cv, Av, Bv; side, uplo, alpha = α, beta = β)
        @test L3Edge.near(Cv, L3Edge.symm_ref(C0, A, B, side, uplo, α, β, true)) && L3Edge.untouched(Cp)
        # alpha exactly zero: A and B are not referenced; beta exactly zero then overwrites C
        An = fill(T(NaN), n, n)
        for f in (PureBLAS.symm!, PureBLAS.hemm!)
            @test f(copy(C0), An, An; side, uplo, alpha = 0, beta = 1) == C0
            @test L3Edge.near(f(copy(C0), An, An; side, uplo, alpha = 0, beta = 2), 2 * C0)
            @test all(iszero, f(fill(T(NaN), n, n), An, An; side, uplo, alpha = 0, beta = 0))
        end
    end
    @test size(PureBLAS.symm!(zeros(0, 3), zeros(0, 0), zeros(0, 3))) == (0, 3)
    @test size(PureBLAS.hemm!(zeros(3, 0), zeros(3, 3), zeros(3, 0))) == (3, 0)
end

@testitem "edge L3: Dual operands with constant, stepped or zero-valued inputs" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    using ForwardDiff: Dual, value, partials
    for N in (1, 3)
        D = Dual{Nothing, Float64, N}
        mkp() = ForwardDiff.Partials(ntuple(_ -> randn(), N))
        mk(sz...) = [D(randn(), mkp()) for _ in CartesianIndices(sz)]
        zerovalued(X) = [D(0.0, partials(x)) for x in X]
        function deq(X, Y)
            size(X) == size(Y) || return false
            ok = maximum(abs, value.(X) .- value.(Y); init = 0.0) <= 1.0e-9 * (1 + maximum(abs ∘ value, Y; init = 0.0))
            for p in 1:N
                ok &= maximum(abs, partials.(X, p) .- partials.(Y, p); init = 0.0) <=
                    1.0e-9 * (1 + maximum(abs, partials.(Y, p); init = 0.0))
            end
            return ok
        end
        exactzero(X) = all(x -> iszero(value(x)) && all(iszero, partials(x)), X)
        α1 = D(1.0, mkp())                    # value one, live partials
        α0 = D(0.0, mkp())                    # value zero, live partials
        αz = D(0.0, ForwardDiff.Partials(ntuple(_ -> 0.0, N)))

        # symm / hemm: constant symmetric A, Dual B and C
        for n in (8, 40), side in ('L', 'R'), uplo in ('U', 'L'), f in (PureBLAS.symm!, PureBLAS.hemm!)
            m = 5; ka = side == 'L' ? n : m
            A = randn(ka, ka); Ad = mk(ka, ka)
            for B in (mk(n, m), zerovalued(mk(n, m))), C0 in (mk(n, m), zerovalued(mk(n, m))), α in (α1, α0), Ax in (A, Ad)
                @test deq(
                    f(copy(C0), Ax, B; side, uplo, alpha = α, beta = α0),
                    L3Edge.symm_ref(C0, Ax, B, side, uplo, α, α0, false)
                )
            end
            @test deq(f(mk(n, m), fill(NaN, ka, ka), mk(n, m); side, uplo, alpha = αz, beta = αz), fill(αz, n, m))
        end

        # rank-k: Dual C with a constant A, a Dual A, and a row-stepped Dual A
        for n in (8, 40), uplo in ('U', 'L'), tr in (false, true)
            k = 5; sz = tr ? (k, n) : (n, k); ts = tr ? 'T' : 'N'; th = tr ? 'C' : 'N'
            A = randn(sz...); Ad = mk(sz...); Av = L3Edge.stepped(Ad)[1]; Bd = mk(sz...)
            for C0 in (mk(n, n), zerovalued(mk(n, n))), α in (α1, α0), (Ax, Aref) in ((A, A), (Ad, Ad), (Av, Ad))
                @test deq(
                    PureBLAS.syrk!(copy(C0), Ax; uplo, trans = ts, alpha = α, beta = α0),
                    L3Edge.rk_ref(C0, Aref, uplo, ts, α, α0, false)
                )
                @test deq(
                    PureBLAS.herk!(copy(C0), Ax; uplo, trans = th, alpha = α, beta = α0),
                    L3Edge.rk_ref(C0, Aref, uplo, ts, α, α0, false)
                )
                @test deq(
                    PureBLAS.syr2k!(copy(C0), Ax, Bd; uplo, trans = ts, alpha = α, beta = α0),
                    L3Edge.r2k_ref(C0, Aref, Bd, uplo, ts, α, α0, false)
                )
                @test deq(
                    PureBLAS.her2k!(copy(C0), Ax, Bd; uplo, trans = th, alpha = α, beta = α0),
                    L3Edge.r2k_ref(C0, Aref, Bd, uplo, ts, α, α0, false)
                )
            end
            C0 = mk(n, n)
            @test deq(PureBLAS.syrk!(copy(C0), fill(NaN, sz...); uplo, trans = ts, alpha = αz, beta = 1), C0)
        end

        # trmm / trsm: Dual B with a constant A, a Dual A, and a row-stepped Dual B
        for k in (8, 40), nrhs in (1, 6), side in ('L', 'R'), uplo in ('U', 'L'), tA in ('N', 'T'), diag in ('N', 'U')
            A = L3Edge.triangular(Float64, k)
            Ad = [D(A[i, j], mkp()) for i in 1:k, j in 1:k]
            B0 = side == 'L' ? mk(k, nrhs) : mk(nrhs, k)
            for α in (α1, α0), Ax in (A, Ad), B1 in (B0, zerovalued(B0))
                @test deq(
                    PureBLAS.trmm!(copy(B1), Ax; side, uplo, transA = tA, diag, alpha = α),
                    L3Edge.trmm_ref(B1, Ax, side, uplo, tA, diag, α)
                )
                @test deq(
                    PureBLAS.trsm!(copy(B1), Ax; side, uplo, transA = tA, diag, alpha = α),
                    L3Edge.trsm_ref(B1, Ax, side, uplo, tA, diag, α)
                )
                Bv, _ = L3Edge.stepped(B1)
                PureBLAS.trsm!(Bv, Ax; side, uplo, transA = tA, diag, alpha = α)
                @test deq(collect(Bv), L3Edge.trsm_ref(B1, Ax, side, uplo, tA, diag, α))
            end
            @test exactzero(PureBLAS.trsm!(copy(B0), fill(NaN, k, k); side, uplo, alpha = αz))
            @test exactzero(PureBLAS.trmm!(copy(B0), fill(NaN, k, k); side, uplo, alpha = αz))
        end
    end
end

@testitem "edge L3: staged ! entries do not allocate at steady state" setup = [L3Edge] begin
    using PureBLAS, LinearAlgebra
    a_tr(f::F, B, A) where {F} = @allocated f(B, A; side = 'L', uplo = 'U')
    a_rk(f::F, C, A) where {F} = @allocated f(C, A; uplo = 'U', beta = 1.0)
    a_r2k(f::F, C, A, B) where {F} = @allocated f(C, A, B; uplo = 'U', beta = 1.0)
    for k in (8, 70)
        A = L3Edge.triangular(Float64, k); Av = L3Edge.stepped(A)[1]; A32 = Float32.(A)
        B = randn(k, 5); Bv = L3Edge.stepped(B)[1]
        for f in (PureBLAS.trmm!, PureBLAS.trsm!), (Bx, Ax) in ((Bv, A), (B, Av), (B, A32))
            a_tr(f, Bx, Ax); a_tr(f, Bx, Ax)
            @test iszero(a_tr(f, Bx, Ax))
        end
        R = randn(k, 6) ./ 8; R32 = Float32.(R); C = randn(k, k); Cv = L3Edge.stepped(C)[1]
        for f in (PureBLAS.syrk!, PureBLAS.herk!), (Cx, Ax) in ((Cv, R), (C, R32))
            a_rk(f, Cx, Ax); a_rk(f, Cx, Ax)
            @test iszero(a_rk(f, Cx, Ax))
        end
        for f in (PureBLAS.syr2k!, PureBLAS.her2k!), (Cx, Ax) in ((Cv, R), (C, R32))
            a_r2k(f, Cx, Ax, R); a_r2k(f, Cx, Ax, R)
            @test iszero(a_r2k(f, Cx, Ax, R))
        end
    end
end
