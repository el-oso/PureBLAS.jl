# Edge cases of the dense LAPACK solvers: views with a row step, mixed-length pivot vectors, option
# letters, empty shapes, argument sizes, and ForwardDiff duals whose values are zero.

@testitem "edge dense: complex potrf! on views that are not unit-row-stride" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x10de)
    @testset "$T n=$n" for T in (ComplexF64, ComplexF32), n in (2, 5, 40, 100)
        G = randn(T, n, n); H = G * G' + n * I
        M = randn(T, 2n, 2n)
        V = view(M, 1:2:(2n), 1:2:(2n)); V .= H
        M0 = copy(M)
        @test PureBLAS.potrf!(V; uplo = 'L') === V
        L = tril(Matrix(V))
        @test L * L' ≈ H rtol = 50 * n * eps(real(T))
        outside = trues(2n, 2n); outside[1:2:(2n), 1:2:(2n)] .= false
        @test M[outside] == M0[outside]                 # nothing outside the view is written
    end
    @testset "index-vector view $T" for T in (ComplexF64, ComplexF32)
        n = 10; idx = collect(2:2:(2n))
        G = randn(T, n, n); H = G * G' + n * I
        M = zeros(T, 2n, 2n); M[idx, idx] .= H
        V = view(M, idx, idx)
        PureBLAS.potrf!(V; uplo = 'L')
        L = tril(Matrix(V))
        @test L * L' ≈ H rtol = 50 * n * eps(real(T))
    end
end

@testitem "edge dense: option letters are validated" begin
    using PureBLAS, LinearAlgebra
    A = [4.0 1.0; 1.0 3.0]
    routines = (
        u -> PureBLAS.potrf!(copy(A); uplo = u), u -> PureBLAS.trcon!(copy(A); uplo = u),
        u -> PureBLAS.pocon!(1.0, copy(A); uplo = u), u -> PureBLAS.trtrs!(copy(A), [1.0, 2.0]; uplo = u),
    )
    for f in routines
        @test_throws ArgumentError f('X')
        @test f('l') == f('L')
        @test f('u') == f('U')
    end
    @test_throws ArgumentError PureBLAS.trcon!(copy(A); diag = 'X')
    @test_throws ArgumentError PureBLAS.trcon!(copy(A); norm = 'X')
    @test_throws ArgumentError PureBLAS.pocon!(1.0, copy(A); norm = 'X')
    @test_throws ArgumentError PureBLAS.gecon!(1.0, copy(A), [1, 2]; norm = 'X')
    @test_throws ArgumentError PureBLAS.trtrs!(copy(A), [1.0, 2.0]; trans = 'X')
    @test_throws ArgumentError PureBLAS.trtrs!(copy(A), [1.0, 2.0]; diag = 'X')
    # B is untouched when the letter is rejected
    b = [1.0, 2.0]
    @test_throws ArgumentError PureBLAS.trtrs!(copy(A), b; uplo = 'X')
    @test b == [1.0, 2.0]
end

@testitem "edge dense: gecon! reads ipiv[1:n] only; condition estimates on empty and singular input" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x6ec0)
    @testset "$T" for T in (Float64, Float32, ComplexF64, ComplexF32)
        Tr = real(T); n = 6
        A = randn(T, n, n) + n * I
        F = copy(A); ip = zeros(Int, n + 6)             # getrf! fills ipiv[1:n]; the tail stays 0
        PureBLAS.getrf!(F, ip)
        for nrm in ('1', 'I')
            an = Tr(opnorm(A, nrm == '1' ? 1 : Inf))
            @test PureBLAS.gecon!(an, F, ip; norm = nrm) == PureBLAS.gecon!(an, F, ip[1:n]; norm = nrm)
        end
        an = Tr(opnorm(A, 1))
        @test_throws DimensionMismatch PureBLAS.gecon!(an, F, ip[1:(n - 1)])
        @test_throws ArgumentError PureBLAS.gecon!(an, F, zeros(Int, n))          # pivot 0 is not a row
        @test_throws ArgumentError PureBLAS.gecon!(an, F, fill(n + 1, n))
        @test iszero(PureBLAS.gecon!(zero(Tr), F, ip))
        # empty matrix: rcond = 1, as dgecon / dpocon / dtrcon
        E = zeros(T, 0, 0)
        @test isone(PureBLAS.gecon!(one(Tr), E, Int[]))
        @test isone(PureBLAS.pocon!(one(Tr), E))
        @test isone(PureBLAS.trcon!(E))
    end
    # The unscaled solves overflow on this factor (Inf − Inf inside the back substitution); the
    # estimate must still be a number, and a tiny one.
    U = triu(ones(4, 4))
    for i in 1:4
        U[i, i] = 1.0e-200
    end
    rc = PureBLAS.trcon!(copy(U); uplo = 'U')
    @test !isnan(rc)
    @test rc <= 1.0e-100
end

@testitem "edge dense: gesvx! ignores equed/R/C unless fact = 'F'" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x5e5f)
    @testset "$T" for T in (Float64, ComplexF64, Float32)
        Tr = real(T); n = 7
        A0 = randn(T, n, n) + n * I; B0 = randn(T, n, 2)
        Xref = A0 \ B0
        for eq in ('N', 'R', 'C', 'B', 'X')
            X, eqo, rc, fe, be, _ = PureBLAS.gesvx!(
                'N', 'N', copy(A0), similar(A0), zeros(Int, n), eq,
                fill(Tr(NaN), n), fill(Tr(NaN), n), copy(B0)
            )
            @test eqo == 'N'
            @test X ≈ Xref rtol = 1000 * eps(Tr)
            @test all(isfinite, fe) && all(isfinite, be)
        end
    end
end

@testitem "edge dense: gesvx! argument checks" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x5e60)
    n = 4
    A0 = randn(n, n) + n * I; B0 = randn(n, 3)
    args(;
        fact = 'E', trans = 'N', A = copy(A0), AF = similar(A0), ip = zeros(Int, n), eq = 'N',
        R = zeros(n), C = zeros(n), B = copy(B0)
    ) = (fact, trans, A, AF, ip, eq, R, C, B)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(R = zeros(n - 2))...)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(C = zeros(n - 2))...)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(ip = zeros(Int, n - 1))...)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(AF = zeros(n - 1, n))...)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(AF = zeros(n, n + 1))...)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(B = randn(n - 1, 3))...)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(A = randn(n, n + 1))...)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args()..., zeros(n, 2), zeros(3), zeros(3))
    @test_throws DimensionMismatch PureBLAS.gesvx!(args()..., zeros(n, 3), zeros(2), zeros(3))
    @test_throws DimensionMismatch PureBLAS.gesvx!(args()..., zeros(n, 3), zeros(3), zeros(2))
    @test_throws ArgumentError PureBLAS.gesvx!(args(fact = 'X')...)
    @test_throws ArgumentError PureBLAS.gesvx!(args(fact = 'n')...)
    @test_throws ArgumentError PureBLAS.gesvx!(args(trans = 'X')...)
    # fact = 'F': equed, the pivots and the scale factors are inputs and are checked
    AF = copy(A0); ip = zeros(Int, n); PureBLAS.getrf!(AF, ip)
    @test_throws ArgumentError PureBLAS.gesvx!(args(fact = 'F', AF = copy(AF), ip = copy(ip), eq = 'X')...)
    @test_throws ArgumentError PureBLAS.gesvx!(args(fact = 'F', AF = copy(AF), ip = zeros(Int, n))...)
    @test_throws ArgumentError PureBLAS.gesvx!(
        args(fact = 'F', AF = copy(AF), ip = copy(ip), eq = 'R', R = zeros(n), C = ones(n))...
    )
    # a rejected call writes nothing
    A = copy(A0); B = copy(B0)
    @test_throws DimensionMismatch PureBLAS.gesvx!(args(A = A, B = B, C = zeros(n - 2))...)
    @test A == A0 && B == B0
    # empty system
    X, eq, rc, = PureBLAS.gesvx!('N', 'N', zeros(0, 0), zeros(0, 0), Int[], 'B', Float64[], Float64[], zeros(0, 2))
    @test size(X) == (0, 2) && eq == 'N' && isone(rc)
end

@testitem "edge dense: gesvx! rcond norm and ferr scaling follow trans and equed" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x5e61)
    solve(tr, As, AF, ip, eq, R, C, B0) =
        PureBLAS.gesvx!('F', tr, copy(As), copy(AF), copy(ip), eq, R, C, copy(B0))
    @testset "$T" for T in (Float64, ComplexF64)
        Tr = real(T); n = 6
        A0 = randn(T, n, n) + n * I; B0 = randn(T, n, 2)
        s = Tr.(2.0 .^ -(0:(n - 1)))                    # powers of two: the scaling is exact
        u = ones(Tr, n)
        # trans = 'N', column-equilibrated system As = A0·diag(s)
        As = A0 * Diagonal(s); AF = copy(As); ip = zeros(Int, n); PureBLAS.getrf!(AF, ip)
        XN, eqN, rcN, feN, beN, _ = solve('N', As, AF, ip, 'N', copy(u), copy(u), B0)
        XC, eqC, rcC, feC, beC, _ = solve('N', As, AF, ip, 'C', copy(u), copy(s), B0)
        @test eqC == 'C'
        @test XC ≈ s .* XN rtol = 8 * eps(Tr)
        @test XC ≈ A0 \ B0 rtol = 1.0e4 * eps(Tr)
        @test feC ≈ feN ./ s[end] rtol = 8 * eps(Tr)   # colcnd = min(s)/max(s) = s[end]
        @test rcC == rcN
        @test rcN ≈ PureBLAS.gecon!(Tr(opnorm(As, 1)), AF, ip; norm = '1') rtol = 1.0e-8
        # trans ≠ 'N', row-equilibrated system Ar = diag(s)·A0: rcond is the ∞-norm condition
        Ar = Diagonal(s) * A0; AFr = copy(Ar); ipr = zeros(Int, n); PureBLAS.getrf!(AFr, ipr)
        for tr in ('T', 'C')
            op = tr == 'T' ? transpose : adjoint
            XN, eqN, rcN, feN, beN, _ = solve(tr, Ar, AFr, ipr, 'N', copy(u), copy(u), B0)
            XR, eqR, rcR, feR, beR, _ = solve(tr, Ar, AFr, ipr, 'R', copy(s), copy(u), B0)
            @test eqR == 'R'
            @test XR ≈ s .* XN rtol = 8 * eps(Tr)
            @test XR ≈ Matrix(op(A0)) \ B0 rtol = 1.0e4 * eps(Tr)
            @test feR ≈ feN ./ s[end] rtol = 8 * eps(Tr)
            @test rcR == rcN
            @test rcN ≈ PureBLAS.gecon!(Tr(opnorm(Ar, Inf)), AFr, ipr; norm = 'I') rtol = 1.0e-8
        end
    end
end

@testitem "edge dense: gesvx! fact = 'E' — ferr bounds the true error, zero row leaves A unscaled" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x5e62)
    @testset "$T trans=$tr" for T in (Float64, ComplexF64), tr in ('N', 'T', 'C')
        Tr = real(T); n = 8
        A0 = (randn(T, n, n) + n * I) * Diagonal(Tr.(10.0 .^ range(0, 6; length = n)))   # graded columns
        B0 = randn(T, n, 2)
        op = tr == 'N' ? identity : tr == 'T' ? transpose : adjoint
        Xref = Matrix(op(big.(A0))) \ big.(B0)          # reference in extended precision
        A = copy(A0); R = zeros(Tr, n); C = zeros(Tr, n)
        X, eq, rc, fe, be, _ = PureBLAS.gesvx!('E', tr, A, similar(A0), zeros(Int, n), 'N', R, C, copy(B0))
        @test eq in ('C', 'B')
        @test A ≈ (eq == 'B' ? Diagonal(R) * A0 * Diagonal(C) : A0 * Diagonal(C))
        @test 0 < rc <= 1
        for j in 1:2
            err = Tr(maximum(abs, X[:, j] .- Xref[:, j]) / maximum(abs, Xref[:, j]))
            @test err <= fe[j]
            @test isfinite(fe[j])
            @test be[j] <= 16 * eps(Tr)
        end
    end
    # An exactly zero row: no equilibration is applied, and the singularity is reported.
    n = 5
    A0 = (randn(n, n) + n * I) * Diagonal(10.0 .^ range(0, 6; length = n)); A0[3, :] .= 0
    A = copy(A0)
    @test_throws SingularException PureBLAS.gesvx!(
        'E', 'N', A, similar(A0), zeros(Int, n), 'N', zeros(n), zeros(n), randn(n, 1)
    )
    @test A == A0
end

@testitem "edge dense: trrfs! argument sizes and LAPACK's epsilon" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x7ff5)
    A = triu(randn(4, 4) + 4I); B = randn(4, 3); X = A \ B
    @test_throws DimensionMismatch PureBLAS.trrfs!('U', 'N', 'N', A, B, X, zeros(1), zeros(3))
    @test_throws DimensionMismatch PureBLAS.trrfs!('U', 'N', 'N', A, B, X, zeros(3), zeros(1))
    @test_throws DimensionMismatch PureBLAS.trrfs!('U', 'N', 'N', A, randn(3, 3), X)
    @test_throws DimensionMismatch PureBLAS.trrfs!('U', 'N', 'N', A, B, randn(5, 3))
    @test_throws DimensionMismatch PureBLAS.trrfs!('U', 'N', 'N', A, B, randn(4, 2))
    @testset "$T $tr" for T in (Float64, ComplexF64), tr in ('N', 'C')
        n = 8
        U = triu(randn(T, n, n) + n * I); Bt = randn(T, n, 2)
        Xt = (tr == 'N' ? U : Matrix(U')) \ Bt
        Fe, Be = PureBLAS.trrfs!('U', tr, 'N', U, Bt, Xt)
        Fr, Br = LA.trrfs!('U', tr, 'N', copy(U), copy(Bt), copy(Xt))
        @test Fe ≈ Fr rtol = 0.25                       # a 2× epsilon would show here
        @test all(Be .<= 8 * eps(real(T)))
    end
end

@testitem "edge dense: getrf! judges a Dual pivot on its value" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    D = ForwardDiff.Dual
    fin(x) = isfinite(ForwardDiff.value(x)) && all(isfinite, ForwardDiff.partials(x))
    # column 1 has value 0 everywhere and a nonzero partial on the candidate pivot
    A1 = [D(0.0, 1.0) D(1.0, 0.0); D(0.0, 0.0) D(1.0, 0.0)]
    A3 = [D(0.0, 1.0, 0.0, 2.0) D(1.0, 0.0, 0.0, 0.0); D(0.0, 0.0, 0.0, 0.0) D(1.0, 0.0, 0.0, 0.0)]
    for A in (A1, A3)
        @test !iszero(A[1, 1])
        F, ip, info = PureBLAS.getrf!(copy(A), zeros(Int, 2))
        @test info == 1                                 # what Float64 reports for the same values
        @test all(fin, F)
    end
    _, _, info = PureBLAS.getrf!([0.0 1.0; 0.0 1.0], zeros(Int, 2))
    @test info == 1
    # A tie in value keeps the first row, as Float64 does, whatever the partials say.
    for p in (1.0, -1.0), q in (0.0, 3.0)
        A = [D(1.0, 0.0, q) D(2.0, 0.0, 0.0); D(-1.0, p, -q) D(3.0, 0.0, 0.0)]
        ip = PureBLAS.getrf!(A, zeros(Int, 2))[2]
        @test ip == PureBLAS.getrf!([1.0 2.0; -1.0 3.0], zeros(Int, 2))[2] == [1, 2]
    end
end

@testitem "edge dense: a driver checks the right-hand side before it factors" begin
    using PureBLAS, LinearAlgebra
    for T in (Float64, ComplexF64), f in (PureBLAS.sysv!, PureBLAS.hesv!)
        A0 = Matrix{T}(4I, 3, 3) + ones(T, 3, 3); A = copy(A0)
        @test_throws "size(B,1) = 2" f('L', A, ones(T, 2))
        @test A == A0
    end
    d = fill(4.0, 3); e = ones(2)
    @test_throws "size(B,1) = 2" PureBLAS.ptsv!(d, e, ones(2))
    @test d == fill(4.0, 3) && e == ones(2)
end

@testitem "edge dense: trcon! ignores the stored diagonal for diag = 'U'" begin
    using PureBLAS
    # The unit triangle is so close to singular that the estimate overflows; rcond is then 0.
    n = 400
    A = [i == j ? NaN : i < j ? -1.0e10 : 0.0 for i in 1:n, j in 1:n]
    B = copy(A); foreach(i -> B[i, i] = 1.0, 1:n)
    r = PureBLAS.trcon!(copy(B); uplo = 'U', diag = 'U')
    @test iszero(r)
    @test isequal(PureBLAS.trcon!(copy(A); uplo = 'U', diag = 'U'), r)
end

@testitem "edge dense: Dual factorizations, solves and inverses with zero-valued entries" begin
    using PureBLAS, LinearAlgebra, Random, ForwardDiff
    Random.seed!(0xd0a1)
    # largest magnitude over values and partials
    dmax(M) = maximum(x -> max(abs(ForwardDiff.value(x)), maximum(abs, ForwardDiff.partials(x))), M)
    @testset "partials=$np n=$n" for np in (1, 3), n in (6, 40)
        # values: tridiagonal (every other entry exactly zero); partials: dense
        S0 = Matrix(SymTridiagonal(fill(4.0, n), fill(1.0, n - 1)))
        Sp = [Matrix(Symmetric(randn(n, n))) for _ in 1:np]
        Sd = ForwardDiff.Dual.(S0, Sp...)
        G0 = S0 + diagm(2 => fill(0.5, n - 2))          # nonsymmetric, still mostly zeros
        Gd = ForwardDiff.Dual.(G0, [randn(n, n) for _ in 1:np]...)
        Bd = ForwardDiff.Dual.(randn(n, 2), [randn(n, 2) for _ in 1:np]...)
        Id = Matrix{eltype(Sd)}(I, n, n)
        tol = 1.0e-9

        Fc = PureBLAS.potrf!(copy(Sd); uplo = 'L'); L = tril(Fc)
        @test dmax(L * L' - Sd) < tol
        Fu = PureBLAS.potrf!(copy(Sd); uplo = 'U'); U = triu(Fu)
        @test dmax(U' * U - Sd) < tol
        X = PureBLAS.potrs!(Fc, copy(Bd); uplo = 'L')
        @test dmax(Sd * X - Bd) < tol
        W = PureBLAS.potri!(copy(Fc); uplo = 'L'); Winv = tril(W) + tril(W, -1)'
        @test dmax(Winv * Sd - Id) < tol

        F, ip, info = PureBLAS.getrf!(copy(Gd), zeros(Int, n))
        @test iszero(info)
        PG = copy(Gd)
        for i in 1:n
            p = ip[i]
            if p != i
                PG[i, :], PG[p, :] = PG[p, :], PG[i, :]
            end
        end
        @test dmax((tril(F, -1) + I) * triu(F) - PG) < tol
        for tr in ('N', 'T')
            Xg = PureBLAS.getrs!(F, ip, copy(Bd); trans = tr)
            @test dmax((tr == 'N' ? Gd : Matrix(transpose(Gd))) * Xg - Bd) < tol
        end
        Ginv = PureBLAS.getri!(copy(F), ip)
        @test dmax(Ginv * Gd - Id) < tol

        Fp, pv, rk, infop = PureBLAS.pstrf!(copy(Sd), zeros(Int, n), -1.0; uplo = 'L')
        @test rk == n && iszero(infop)
        Lp = tril(Fp)
        @test dmax(Lp * Lp' - Sd[pv, pv]) < tol
    end
end

@testitem "edge dense: pstrf! default tolerance and the rank-0 exits" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    @testset "$T uplo=$uplo" for T in (Float64, Float32, ComplexF64, ComplexF32), uplo in ('L', 'U')
        Tr = real(T)
        # Second pivot at 0.75·n·eps·max_diag: above LAPACK's n·(eps/2)·max_diag, below n·eps·max_diag.
        A = T[1 0; 0 1.5 * eps(Tr)]
        F, pv, rk, info = PureBLAS.pstrf!(copy(A), zeros(Int, 2), -1.0; uplo)
        @test rk == 2 && iszero(info)
        @test rk == LA.pstrf!(uplo, copy(A), -1.0)[3]
        # No positive diagonal entry: rank 0, info 1, A untouched.
        N = T[-3 2; 2 -1]
        F, pv, rk, info = PureBLAS.pstrf!(copy(N), zeros(Int, 2), -1.0; uplo)
        @test iszero(rk) && info == 1
        @test F == N
        @test pv == [1, 2]
        # NaN on the leading diagonal: same exit.
        Q = T[NaN 1; 1 2]
        F, pv, rk, info = PureBLAS.pstrf!(copy(Q), zeros(Int, 2), -1.0; uplo)
        @test iszero(rk) && info == 1
        @test isequal(F, Q)
    end
end

@testitem "edge dense: getrf! pad buffer settles when tall and wide shapes alternate" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x1ad5)
    function alternate!(W1, A1, W2, A2, ip)
        copyto!(W1, A1); PureBLAS.getrf!(W1, ip)
        copyto!(W2, A2); PureBLAS.getrf!(W2, ip)
        return nothing
    end
    # Leading dimensions that take the padded route: a multiple of 512 rows (real), of 256 (complex).
    @testset "$T" for (T, m, n) in ((Float64, 1024, 512), (ComplexF64, 512, 256))
        A1 = randn(T, m, n); A2 = randn(T, n, m)
        W1 = similar(A1); W2 = similar(A2); ip = zeros(Int, n)
        alternate!(W1, A1, W2, A2, ip); alternate!(W1, A1, W2, A2, ip)
        bytes = @allocated alternate!(W1, A1, W2, A2, ip)
        @test bytes < 65536                             # one pad buffer is megabytes
        # the settled buffer still gives a correct factorization of the tall matrix
        F = copy(A1); p = zeros(Int, n); PureBLAS.getrf!(F, p)
        L = tril(F, -1)
        for i in 1:n
            L[i, i] = 1
        end
        U = triu(F)[1:n, :]
        PA = copy(A1)
        for i in 1:n
            q = p[i]
            if q != i
                PA[i, :], PA[q, :] = PA[q, :], PA[i, :]
            end
        end
        @test L * U ≈ PA rtol = 1.0e-10
    end
end

@testitem "edge dense: a pivot outside the matrix throws and nothing is written" begin
    using PureBLAS, LinearAlgebra
    n = 5
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        A = randn(T, n, n) + 5I; F = copy(A); ip = zeros(Int, n); PureBLAS.getrf!(F, ip)
        S = A + transpose(A); H = A + A'
        FS = copy(S); is = zeros(Int, n); PureBLAS.sytrf!(FS, is; uplo = 'L')
        FH = copy(H); ih = zeros(Int, n); PureBLAS.hetrf!(FH, ih; uplo = 'L')
        AB = zeros(T, 4, n)                                       # kl = ku = 1
        for j in 1:n, i in max(1, j - 1):min(n, j + 1)
            AB[3 + i - j, j] = A[i, j]
        end
        ib = zeros(Int, n); PureBLAS.gbtrf!(1, 1, n, AB, ib)
        dl = ones(T, n - 1); d = fill(T(4), n); du = ones(T, n - 1); du2 = zeros(T, n - 2); it = zeros(Int, n)
        PureBLAS.gttrf!(dl, d, du, du2, it)
        for p in (0, n + 1, 2n + 5, -(n + 1)), k in (1, n)
            bad(v) = (w = copy(v); w[k] = p; w)
            B0 = randn(T, n, 2); B = copy(B0); X = copy(F)
            for t in ('N', 'T')
                @test_throws "getrs!: ipiv" PureBLAS.getrs!(F, bad(ip), B; trans = t)
                @test_throws "gbtrs!: ipiv" PureBLAS.gbtrs!(t, 1, 1, n, AB, bad(ib), B)
            end
            @test_throws "sytrs!: ipiv" PureBLAS.sytrs!(FS, bad(is), B; uplo = 'L')
            @test_throws "hetrs!: ipiv" PureBLAS.hetrs!(FH, bad(ih), B; uplo = 'L')
            @test B == B0
            if k < n                                              # any value other than k means k + 1
                G = fill(T(7), n + 4, 2); V = view(G, 3:(n + 2), :); V .= B0
                PureBLAS.gttrs!('N', dl, d, du, du2, bad(it), V)
                @test all(==(T(7)), G[[1, 2, n + 3, n + 4], :])
            end
            @test_throws "getri!: ipiv" PureBLAS.getri!(X, bad(ip))
            @test X == F
            Y = copy(FS)
            for half in ([1, 2, 3, 4, -5], [1, -3, 3, 4, 5], [-2, -2, -4, 4, 5], [-1, -2, 3, 4, 5])
                @test_throws "sytrs!: ipiv" PureBLAS.sytrs!(FS, half, B; uplo = 'L')
                @test_throws "sytri!: ipiv" PureBLAS.sytri!(Y, half; uplo = 'U')
            end
            @test_throws "sytri!: ipiv" PureBLAS.sytri!(Y, bad(is); uplo = 'L')
            @test_throws "syconv!: ipiv" PureBLAS.syconv!('L', Y, bad(is))
            @test Y == FS
        end
        B = randn(T, n, 2)
        @test A * PureBLAS.getrs!(F, ip, copy(B)) ≈ B
        @test S * PureBLAS.sytrs!(FS, is, copy(B); uplo = 'L') ≈ B
    end
end

@testitem "edge dense: the Bunch-Kaufman pivot check decides every short list as the block walk does" begin
    using PureBLAS, Random
    # The definition: walk the blocks; a positive entry is one row, a negative one needs an equal partner.
    function walk(ip)
        n = length(ip); k = 1
        while k <= n
            p = ip[k]
            1 <= abs(p) <= n || return false
            p > 0 && (k += 1; continue)
            (k < n && ip[k + 1] == p) || return false
            k += 2
        end
        return true
    end
    accepts(ip) = try
        PureBLAS._check_ipiv_bk(:sytrs!, ip, length(ip)); true
    catch err
        err isa ArgumentError || rethrow(); false
    end
    differ = 0; valid = Ref(0); total = Ref(0)
    differs(ip) = (total[] += 1; w = walk(ip); valid[] += w; w != accepts(ip))
    for n in 0:5
        differ += count(t -> differs(collect(Int, t)), Iterators.product(ntuple(_ -> (-n - 1):(n + 1), n)...))
    end
    rng = MersenneTwister(53)
    lists = map(1:20_000) do _
        ip = Int[]; n = rand(rng, 6:40)
        while length(ip) < n
            p = rand(rng, 1:4); rand(rng, Bool) ? push!(ip, p) : append!(ip, (-p, -p))
        end
        rand(rng, Bool) && (ip[rand(rng, eachindex(ip))] = rand(rng, -4:4))
        ip
    end
    differ += count(differs, lists)
    @test differ == 0
    @test 1000 < valid[] < total[] - 1000                       # both verdicts occur
end
