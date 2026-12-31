# Edge cases of the QR family, the least-squares drivers and the symmetric eigensolvers: element types
# off the tuned path, views with a row step, argument sizes and option letters, empty and all-zero
# input, LAPACK's output conventions (pivot mask, residual rows), and convergence status.

@testitem "edge qr: blocked complex geqrf! for both complex types" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x0c32)
    # Tall and thin, just past the size where the complex factorization turns blocked.
    function check(::Type{T}) where {T}
        n = 40
        m = PureBLAS._zqr_unblk_max(T) ÷ (sizeof(T) * n) + 16
        A0 = randn(T, m, n)
        F = copy(A0); tau = zeros(T, n)
        @test PureBLAS.geqrf!(F, tau) === F
        @test all(isfinite, F) && all(isfinite, tau)
        R = triu(F[1:n, :])
        @test abs.(R) ≈ abs.(qr(A0).R) rtol = sqrt(eps(real(T)))
        C = zeros(T, m, n); C[1:n, :] = R
        PureBLAS.ormqr!('L', 'N', F, tau, C)               # Q·[R; 0]
        @test C ≈ A0 rtol = sqrt(eps(real(T)))
    end
    # Alternating the types reuses whatever workspace the previous call left behind.
    for T in (ComplexF64, ComplexF32, ComplexF64, ComplexF32)
        check(T)
    end
end

@testitem "edge qr: geqrf! on a view with a row step" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x0c33)
    @testset "$T $m×$n" for T in (Float64, Float32, ComplexF64, ComplexF32),
            (m, n) in ((8, 5), (5, 8), (80, 70), (150, 40))

        k = min(m, n)
        M = randn(T, 2m, n); M0 = copy(M)
        V = view(M, 1:2:(2m), :)
        F = Matrix(V); tau = zeros(T, k); PureBLAS.geqrf!(F, tau)      # dense reference, same routine
        tauv = zeros(T, k)
        @test PureBLAS.geqrf!(V, tauv) === V
        @test Matrix(V) ≈ F rtol = 200 * k * eps(real(T))
        @test tauv ≈ tau rtol = 200 * k * eps(real(T))
        @test M[2:2:(2m), :] == M0[2:2:(2m), :]                         # rows outside the view
    end
    @testset "index-vector rows $T" for T in (Float64, ComplexF64)
        m, n = 12, 7; idx = collect(1:2:(2m))
        M = randn(T, 2m, n); M0 = copy(M)
        V = view(M, idx, :)
        F = Matrix(V); tau = zeros(T, n); PureBLAS.geqrf!(F, tau)
        tauv = zeros(T, n); PureBLAS.geqrf!(V, tauv)
        @test Matrix(V) ≈ F rtol = 1.0e-10
        @test M[2:2:(2m), :] == M0[2:2:(2m), :]
    end
end

@testitem "edge qr: empty shapes return at once" begin
    using PureBLAS, LinearAlgebra
    @testset "$T" for T in (Float64, Float32, ComplexF64, ComplexF32)
        for (m, n) in ((0, 0), (0, 3), (3, 0))
            A = zeros(T, m, n)
            @test PureBLAS.geqrf!(A, T[]) === A
            jpvt = fill(7, n)
            PureBLAS.geqp3!(A, jpvt, T[])
            @test jpvt == collect(1:n)
        end
        C = ones(T, 4, 2)
        @test PureBLAS.ormqr!('L', 'N', zeros(T, 4, 0), T[], C) === C
        @test C == ones(T, 4, 2)
    end
    d = [1.0, 2.0]; e = [0.5]
    Z = PureBLAS.stein!(d, e, Float64[], Int[], [2])
    @test size(Z) == (2, 0)
end

@testitem "edge qr: orm*/orgqr argument checks" begin
    using PureBLAS, LinearAlgebra
    @testset "$T" for T in (Float64, ComplexF64)
        tall = randn(T, 7, 4); wide = randn(T, 4, 7); tau = randn(T, 4)
        # (routine, reflector matrix): Q has order 7 in every case
        cases = (
            (PureBLAS.ormqr!, tall), (PureBLAS.ormql!, tall),
            (PureBLAS.ormlq!, wide), (PureBLAS.ormrq!, wide), (PureBLAS.ormrz!, wide),
        )
        for (f, A) in cases
            C0 = randn(T, 7, 7)
            for (side, C) in (('L', randn(T, 6, 7)), ('R', randn(T, 7, 6)), ('L', randn(T, 8, 7)), ('R', randn(T, 7, 8)))
                Cc = copy(C)
                @test_throws DimensionMismatch f(side, 'N', copy(A), tau, Cc)
                @test Cc == C                                  # nothing written before the throw
            end
            @test_throws DimensionMismatch f('L', 'N', copy(A), randn(T, 5), copy(C0))   # more τ than reflectors
            @test_throws ArgumentError f('X', 'N', copy(A), tau, copy(C0))
            @test_throws ArgumentError f('L', 'X', copy(A), tau, copy(C0))
            @test f('l', 'n', copy(A), tau, copy(C0)) == f('L', 'N', copy(A), tau, copy(C0))
            if T <: Complex
                @test_throws ArgumentError f('L', 'T', copy(A), tau, copy(C0))
            end
        end
        @test_throws "length(tau)" PureBLAS.orgqr!(randn(T, 6, 4), randn(T, 2), 3)
    end
end

@testitem "edge qr: orm* against LAPACK for every side and trans" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x0c34)
    @testset "$T" for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = 500 * eps(real(T))
        transes = T <: Complex ? ('N', 'C') : ('N', 'T', 'C')
        m, k = 9, 5
        # Each entry: factors (A, τ) in LAPACK's convention, the PureBLAS routine and the LAPACK one.
        Fqr = randn(T, m, k); tqr = zeros(T, k); LA.geqrf!(Fqr, tqr)
        Flq = randn(T, k, m); tlq = zeros(T, k); PureBLAS.gelqf!(Flq, tlq)
        Fql = randn(T, m, k); tql = zeros(T, k); PureBLAS.geqlf!(Fql, tql)
        Frq = randn(T, k, m); trq = zeros(T, k); PureBLAS.gerqf!(Frq, trq)
        Frz = triu(randn(T, k, m)); trz = zeros(T, k); PureBLAS.tzrzf!(Frz, trz)
        cases = (
            ("ormqr", PureBLAS.ormqr!, LA.ormqr!, Fqr, tqr), ("ormlq", PureBLAS.ormlq!, LA.ormlq!, Flq, tlq),
            ("ormql", PureBLAS.ormql!, LA.ormql!, Fql, tql), ("ormrq", PureBLAS.ormrq!, LA.ormrq!, Frq, trq),
            ("ormrz", PureBLAS.ormrz!, LA.ormrz!, Frz, trz),
        )
        @testset "$name side=$side trans=$trans" for (name, f, fl, F, tau) in cases, side in ('L', 'R'), trans in transes
            C = side == 'L' ? randn(T, m, 4) : randn(T, 4, m)
            tl = (T <: Real && trans == 'C') ? 'T' : trans          # LAPACK's real routines take 'T'
            ref = fl(side, tl, copy(F), copy(tau), copy(C))
            got = f(side, trans, copy(F), copy(tau), copy(C))
            @test got ≈ ref rtol = tol
        end
    end
end

@testitem "edge qr: geqp3 pivot mask (LAPACK's jpvt on entry) and output-only jpvt natively" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x0c35)
    s = findfirst(n -> PureBLAS._geqp3_blocked(n, n), 1:1000)
    blocked = isnothing(s) ? () : ((s + 5, s + 5, [2, 3, s]),)
    shapes = ((8, 6, [2, 5]), (4, 6, [1, 2, 3, 5, 6]), (6, 4, [1, 2, 3, 4]), (5, 5, Int[]), (7, 5, [5]), blocked...)
    @testset "$T $m×$n fixed=$fixed" for T in (Float64, Float32, ComplexF64, ComplexF32), (m, n, fixed) in shapes
        A0 = randn(T, m, n); k = min(m, n)
        mask = zeros(Int, n); mask[fixed] .= 1
        F = copy(A0); jp = copy(mask); tau = zeros(T, k)
        PureBLAS._geqp3!(F, jp, tau, true)
        Fl = copy(A0); jl = copy(mask); tl = zeros(T, k)
        LA.geqp3!(Fl, jl, tl)
        @test jp == jl
        nf = length(fixed)
        @test sort(jp[1:nf]) == sort(fixed)                         # the fixed columns lead
        @test abs.(triu(F)[1:k, :]) ≈ abs.(triu(Fl)[1:k, :]) rtol = 2000 * eps(real(T))
        # A[:, jpvt] = Q·R with the reflectors and τ returned
        C = zeros(T, m, n); C[1:k, :] = triu(F)[1:k, :]
        LA.ormqr!('L', 'N', copy(F), copy(tau), C)
        @test C ≈ A0[:, jp] rtol = 2000 * eps(real(T))
    end
    @testset "native geqp3! ignores jpvt on entry $T" for T in (Float64, ComplexF64)
        A0 = randn(T, 9, 6)
        F1 = copy(A0); j1 = zeros(Int, 6); t1 = zeros(T, 6); PureBLAS.geqp3!(F1, j1, t1)
        F2 = copy(A0); j2 = fill(1, 6); t2 = zeros(T, 6); PureBLAS.geqp3!(F2, j2, t2)
        @test j1 == j2 && F1 == F2 && t1 == t2
    end
    @testset "_gelsy! with a mask $T" for T in (Float64, ComplexF64)
        m, n = 12, 6
        A = randn(T, m, n); b0 = randn(T, m, 2)
        B = copy(b0); jp = zeros(Int, n); jp[4] = 1
        Bs, rk = PureBLAS._gelsy!(copy(A), B, jp, -1.0, true)
        @test rk == n && jp[1] == 4
        X = Bs[1:n, :]
        @test norm(A' * (A * X - b0)) <= 1.0e-10 * (norm(A)^2 * norm(X) + norm(A) * norm(b0))
        B2 = copy(b0); j2 = fill(1, n)                              # the native entry ignores jpvt on entry
        PureBLAS.gelsy!(copy(A), B2, j2, -1.0)
        @test B2[1:n, :] ≈ X rtol = 1.0e-9
    end
end

@testitem "edge qr: gels! on an all-zero or empty matrix returns the zero solution" begin
    using PureBLAS, LinearAlgebra
    @testset "$T $m×$n" for T in (Float64, Float32, ComplexF64, ComplexF32), (m, n) in ((5, 3), (3, 5), (4, 4))
        B = ones(T, max(m, n), 2)
        PureBLAS.gels!('N', zeros(T, m, n), B)
        @test all(iszero, B[1:n, :])
    end
    B = zeros(0, 2)
    @test PureBLAS.gels!('N', zeros(0, 0), B)[2] === B
end

@testitem "edge qr: gelsd! default rank cut in the precision of the data, and residual rows" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x0c36)
    @testset "Float32 rank-$r default rcond" for r in (1, 3)
        m, n = 20, 10
        A = randn(Float32, m, r) * randn(Float32, r, n)
        b0 = randn(Float32, m, 2)
        for rcond in (-1.0, 0.0, 2.0)                               # each of these selects the default
            B = copy(b0)
            _, rk, s = PureBLAS.gelsd!(copy(A), B, rcond)
            @test rk == r
            @test B[1:n, :] ≈ pinv(Float64.(A); rtol = 1.0e-4) * b0 rtol = 1.0e-2
        end
        _, rk, _ = PureBLAS.gelsd!(copy(A), copy(b0), 1.0e-3)       # an explicit rcond is used as given
        @test rk == r
    end
    # For m > n and full rank, the sum of squares of rows n+1:m of each column is the residual sum of
    # squares. cond = 1 takes the bidiagonal path where there is one, cond = 1e8 the SVD path.
    @testset "residual rows $T cond=$cnd" for T in (Float64, Float32, ComplexF64, ComplexF32), cnd in (1.0, 1.0e8)
        (real(T) === Float32 && cnd > 1) && continue                # 1e8 is rank-deficient in single precision
        m, n = 24, 9
        U = Matrix(qr(randn(T, m, m)).Q)[:, 1:n]; V = Matrix(qr(randn(T, n, n)).Q)
        sv = exp.(range(0, -log(cnd); length = n))
        A = U * Diagonal(T.(sv)) * V'
        b0 = randn(T, m, 3)
        A1 = copy(A); B = copy(b0)
        _, rk, _ = PureBLAS.gelsd!(A1, B, 1.0e-14)
        @test rk == n
        X = B[1:n, :]
        for j in 1:3
            @test sum(abs2, B[(n + 1):m, j]) ≈ norm(A * X[:, j] - b0[:, j])^2 rtol = 1.0e4 * eps(real(T)) * cnd
        end
    end
end

@testitem "edge qr: gglse! leaves dgglse's residual in c" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x0c37)
    @testset "$T m=$m n=$n p=$p" for T in (Float64, Float32, ComplexF64, ComplexF32),
            (m, n, p) in ((10, 6, 3), (6, 6, 2), (5, 7, 4), (9, 4, 4), (8, 5, 0))

        A0 = randn(T, m, n); c0 = randn(T, m); B0 = randn(T, p, n); d0 = B0 * randn(T, n)
        tol = 5000 * eps(real(T))
        A = copy(A0); c = copy(c0); B = copy(B0); d = copy(d0)
        x, res = PureBLAS.gglse!(A, c, B, d)
        @test A == A0 && d == d0                                    # documented as left unchanged
        @test norm(B0 * x - d0) <= tol * (norm(B0) * norm(x) + norm(d0) + 1)
        r = norm(A0 * x - c0)
        @test res ≈ r atol = tol * (norm(A0) * norm(x) + norm(c0))
        @test sqrt(sum(abs2, c[(n - p + 1):m]; init = zero(real(T)))) ≈ r atol = tol * (norm(A0) * norm(x) + norm(c0))
        xl, resl = LA.gglse!(copy(A0), copy(c0), copy(B0), copy(d0))
        @test x ≈ xl rtol = sqrt(eps(real(T)))
        @test res^2 ≈ abs(resl) atol = sqrt(eps(real(T))) * (abs(resl) + 1)
    end
    @testset "x must not alias A or c" begin
        A = randn(6, 4); c = randn(6)
        @test_throws ArgumentError PureBLAS.gglse!(A, c, randn(2, 4), randn(2), view(c, 1:4))
    end
end

@testitem "edge qr: LAPACK.gglse! through the forward returns the squared residual" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x0c38)
    PureBLAS.activate()
    try
        @testset "$T" for T in (Float64, ComplexF64)
            A = randn(T, 10, 6); c = randn(T, 10); B = randn(T, 3, 6); d = B * randn(T, 6)
            x, res = LA.gglse!(copy(A), copy(c), copy(B), copy(d))
            @test norm(B * x - d) < 1.0e-10 * (norm(B) * norm(x) + norm(d))
            @test abs(res) ≈ norm(A * x - c)^2 rtol = 1.0e-9
        end
    finally
        PureBLAS.deactivate()
    end
end

@testitem "edge qr: stebz! returns the diagonal exactly for 1×1 blocks" begin
    using PureBLAS, LinearAlgebra
    @testset "$T order=$order" for T in (Float64, Float32), order in ('B', 'E')
        d = T[1, 1.0e-20, -3, 2.5e-7, 0]; e = zeros(T, 4)
        w, iblock, isplit, info = PureBLAS.stebz!('A', order, T(0), T(0), 0, 0, T(-1), copy(d), copy(e))
        @test iszero(info)
        @test sort(w) == sort(d)
        # a 1×1 block between two larger ones
        d2 = T[2, 3, 1.0e-12, 5, 4]; e2 = T[1, 0, 0, 1]
        w2, ib2, is2, info2 = PureBLAS.stebz!('A', 'B', T(0), T(0), 0, 0, T(-1), copy(d2), copy(e2))
        @test iszero(info2) && w2[3] == d2[3] && ib2[3] == 2
        @test sort(w2) ≈ eigvals(SymTridiagonal(d2, e2)) atol = 600 * eps(T)
    end
end

@testitem "edge qr: stein! validates the eigenvalue order and reports status" begin
    using PureBLAS, LinearAlgebra
    d = [3.0, 1.0, 4.0, 2.0]; e = [0.5, 0.0, 0.5]                   # two 2×2 blocks with interleaved spectra
    A = Matrix(SymTridiagonal(d, e))
    wb, ibb, isb, info = PureBLAS.stebz!('A', 'B', 0.0, 0.0, 0, 0, -1.0, copy(d), copy(e))
    @test iszero(info) && issorted(ibb)
    Z = PureBLAS.stein!(d, e, wb, ibb, isb)
    @test norm(A * Z - Z * Diagonal(wb)) < 1.0e-12
    @test norm(Z' * Z - I) < 1.0e-12
    ifail = fill(9, 4); Z2 = zeros(4, 4)
    @test iszero(PureBLAS._stein_info!(d, e, wb, ibb, isb, Z2, ifail))
    @test Z2 == Z && all(iszero, ifail)

    we, ibe, ise, _ = PureBLAS.stebz!('A', 'E', 0.0, 0.0, 0, 0, -1.0, copy(d), copy(e))
    @test issorted(we) && !issorted(ibe)                            # the entire-matrix order mixes the blocks
    Zs = fill(7.0, 4, 4)
    @test_throws "non-decreasing" PureBLAS.stein!(d, e, we, ibe, ise, Zs)
    @test all(==(7.0), Zs)                                          # rejected before Z is written
    @test_throws "ascending within each block" PureBLAS.stein!(d, e, reverse(wb), [1, 1, 2, 2], isb, Zs)
    @test_throws ArgumentError PureBLAS.stein!(d, e, wb, [0, 1, 2, 2], isb, Zs)
    @test_throws ArgumentError PureBLAS.stein!(d, e, wb, [1, 1, 3, 3], [2, 4], Zs)
    @test_throws ArgumentError PureBLAS.stein!(d, e, wb, ibb, [2, 9], Zs)
    @test_throws ArgumentError PureBLAS.stein!(d, e, wb, ibb, [3, 2], Zs)
    @test_throws DimensionMismatch PureBLAS.stein!(d, e, wb, [1, 1], isb, Zs)
    @test all(==(7.0), Zs)
end

@testitem "edge qr: the tridiagonal QL/QR iteration returns dsteqr's info" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x0c39)
    @testset "$T n=$n" for T in (Float64, Float32), n in (1, 2, 12, 40)
        d = randn(T, n); e = randn(T, n - 1)
        S = Matrix(SymTridiagonal(copy(d), copy(e)))
        Z = Matrix{T}(I, n, n)
        @test iszero(PureBLAS._steqr!('I', d, e, Z))
        @test Z * Diagonal(d) * Z' ≈ S rtol = 500 * n * eps(T)
        @test issorted(d)
    end
    # An iteration that cannot converge reports how many off-diagonals remain.
    d = fill(NaN, 5); e = fill(NaN, 4)
    @test PureBLAS._steqr!('N', d, e, nothing) > 0
    # jobz = 'V' reports a zero status on ordinary input, at a size that merges subproblems.
    A = randn(60, 60); A = (A + A') / 2
    w, Z, info = PureBLAS._syev!('V', 'L', copy(A))
    @test iszero(info)
    @test norm(A * Z - Z * Diagonal(w)) < 1.0e-11 * norm(A)
end

@testitem "edge qr: syev eigenvectors for clustered spectra" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x0c3a)
    @testset "$T n=$n gap=$gap" for T in (Float64, Float32), n in (30, 70), gap in (0.0, 4.0, 20.0, 100.0)
        Q = Matrix(qr(randn(T, n, n)).Q)
        # Three clusters whose members are `gap` units of roundoff apart, plus a spread tail.
        lam = T[i <= n ÷ 2 ? 1 + (i % 3) + gap * eps(T) * i : 4 + i / T(n) for i in 1:n]
        A = Q * Diagonal(lam) * Q'; A = (A + A') / 2
        @testset "uplo=$uplo" for uplo in ('L', 'U')
            w, Z, info = PureBLAS._syev!('V', uplo, copy(A))
            @test iszero(info)
            @test norm(A * Z - Z * Diagonal(w)) <= 50 * n * eps(T) * norm(A)
            @test norm(Z' * Z - I) <= 50 * n * eps(T)
            @test w ≈ sort(lam) atol = 50 * n * eps(T) * maximum(abs, lam)
        end
    end
end

@testitem "edge qr: sygvd!/hegvd! agree with LAPACK" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x0c3b)
    @testset "$T n=$n" for T in (Float64, ComplexF64), n in (1, 6, 40)
        X = randn(T, n, n); A = (X + X') / 2
        Y = randn(T, n, n); B = Y * Y' + n * I
        f = T <: Complex ? PureBLAS.hegvd! : PureBLAS.sygvd!
        out = f(1, 'V', 'L', copy(A), copy(B))
        w = out[1]; Zg = out[2]
        wl = LA.sygvd!(1, 'N', 'L', copy(A), copy(B))[1]
        @test w ≈ wl rtol = 1.0e-9
        @test norm(A * Zg - B * Zg * Diagonal(w)) < 1.0e-9 * norm(A) * norm(B)
    end
end

@testitem "edge qr: _syev! on a dual matrix that is not a dense strided array" begin
    using PureBLAS, LinearAlgebra, ForwardDiff, Random
    using ForwardDiff: Dual, value, partials
    Random.seed!(0x0c3c)
    @testset "$V n=$n jobz=$jobz" for V in (Float64, Float32), n in (1, 6, 30), jobz in ('N', 'V')
        X = randn(V, n, n); Av = X * X' + V(n) * I; Av = (Av + Av') / 2
        Y = randn(V, n, n); Ap = (Y + Y') / 2
        A = Dual{Nothing}.(Av, Ap)
        M = fill(Dual{Nothing}(V(NaN), V(NaN)), 2n, 2n); M[1:2:(2n), 1:2:(2n)] .= A
        w, Z, info = PureBLAS._syev!(jobz, 'L', view(M, 1:2:(2n), 1:2:(2n)))
        wd, Zd, infod = PureBLAS._syev!(jobz, 'L', copy(A))
        @test iszero(info) && iszero(infod)
        @test value.(w) == value.(wd) && partials.(w, 1) == partials.(wd, 1)
        @test value.(Z) == value.(Zd) && partials.(Z, 1) == partials.(Zd, 1)
        @test value.(w) ≈ eigvals(Symmetric(Av)) rtol = 200 * n * eps(V)
        @test all(x -> isnan(value(x)), M[2:2:(2n), :])             # the view's gaps are not written
    end
end

@testitem "edge qr: owned workspaces keep the largest extent of each dimension" begin
    using PureBLAS
    # A tall and a wide request in turn: after one of each, both are served by the same buffers.
    for ws in (PureBLAS._qr_ws, PureBLAS._qr_ws_c)
        ws(300, 40, 8); ws(40, 300, 8)
        tall = ws(300, 40, 8); wide = ws(40, 300, 8)
        @test all(tall .=== wide)
        V, Tm, G, Wb = wide
        @test size(V, 1) >= 300 && size(V, 2) >= 8 && size(Tm, 1) >= 8 && size(G, 1) >= 8 && size(Wb, 2) >= 300
    end
    w = PureBLAS._TRDWork{Float64, Float64}()
    PureBLAS._trd_grow!(w, 100, 4); PureBLAS._trd_grow!(w, 50, 8)
    W = w.W
    @test size(W) == (100, 8) && length(w.tmp) == 8
    PureBLAS._trd_grow!(w, 100, 4); PureBLAS._trd_grow!(w, 50, 8)
    @test w.W === W
end
