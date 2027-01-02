# Edge cases of the symmetric-indefinite, band, packed and tridiagonal LAPACK routines: empty
# problems, argument checks, dual numbers with zero-valued pivots, right-hand sides that are vectors
# or views, and the failure index of the Cholesky-type factorizations.

@testitem "edge banded: n = 0 returns at once, natively and through the C ABI" begin
    using PureBLAS, LinearAlgebra
    @testset "$T" for T in (Float64, ComplexF64)
        R = real(T)
        for B in (T[], zeros(T, 0, 3))
            @test PureBLAS.pttrs!(R[], T[], B) === B
            _, _, Bo, info = PureBLAS.ptsv!(R[], T[], B)
            @test iszero(info)
            @test Bo === B
            @test PureBLAS.gtsv!(T[], T[], T[], B) === B
            @test PureBLAS.gttrs!('N', T[], T[], T[], T[], Int[], B) === B
            @test PureBLAS.gbtrs!('N', 1, 1, 0, zeros(T, 4, 0), Int[], B) === B
            @test PureBLAS.pbtrs!(zeros(T, 2, 0), B) === B
            @test PureBLAS.pptrs!(T[], B) === B
            @test PureBLAS.sytrs!(zeros(T, 0, 0), Int[], B) === B
            @test PureBLAS.hetrs!(zeros(T, 0, 0), Int[], B) === B
        end
        @test isempty(PureBLAS.gttrf!(T[], T[], T[], T[], Int[])[5])
        @test iszero(PureBLAS.pttrf!(R[], T[])[3])
        @test iszero(PureBLAS.sytrf!(zeros(T, 0, 0), Int[]))
        @test iszero(PureBLAS.hetrf!(zeros(T, 0, 0), Int[]))
        @test size(PureBLAS.pbtrf!(zeros(T, 2, 0))) == (2, 0)
        @test isempty(PureBLAS.pptrf!(T[]))
    end

    # C ABI with N = 0 and NRHS = 2. Every pointer is aimed INSIDE a larger buffer, so an access at
    # index 0 or at any other index lands in memory this test owns and shows up as a changed value.
    f(name) = getfield(PureBLAS, Symbol(name, "_64_"))
    n = Int64[0]; nrhs = Int64[2]; ldb = Int64[2]
    for name in ("dpttrs", "dptsv", "dgtsv")
        dbuf = fill(3.0, 4); ebuf = fill(5.0, 4); lbuf = fill(5.0, 4); bbuf = fill(6.0, 8); info = Int64[-1]
        GC.@preserve n nrhs ldb dbuf ebuf lbuf bbuf info begin
            pd = pointer(dbuf, 2); pe = pointer(ebuf, 2); pl = pointer(lbuf, 2); pb = pointer(bbuf, 3)
            if name == "dgtsv"
                f(name)(pointer(n), pointer(nrhs), pl, pd, pe, pb, pointer(ldb), pointer(info))
            else
                f(name)(pointer(n), pointer(nrhs), pd, pe, pb, pointer(ldb), pointer(info))
            end
        end
        @test iszero(info[1])
        @test all(==(6.0), bbuf)
        @test all(==(3.0), dbuf)
        @test all(==(5.0), ebuf)
        @test all(==(5.0), lbuf)
    end
    dbuf = fill(3.0, 4); info = Int64[-1]; ip = fill(Int64(9), 4)
    GC.@preserve n dbuf info ip begin
        p = pointer(dbuf, 2)
        f("dgttrf")(pointer(n), p, p, p, p, pointer(ip, 2), pointer(info))
    end
    @test iszero(info[1])
    @test all(==(3.0), dbuf)
    @test all(==(9), ip)
end

@testitem "edge banded: wrong sizes and options throw before any write" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!("edge banded argument checks")
    T = ComplexF64
    n = 6

    # ── gbtrs! ──
    kl = 2; ku = 1
    function gbpack(A, kl, ku)
        m = size(A, 2); AB = zeros(eltype(A), 2kl + ku + 1, m)
        for j in 1:m, i in max(1, j - ku):min(m, j + kl)
            AB[kl + ku + 1 + i - j, j] = A[i, j]
        end
        return AB
    end
    A = zeros(T, n, n)
    for j in 1:n, i in max(1, j - ku):min(n, j + kl)
        A[i, j] = i == j ? T(8) : randn(T)
    end
    AB, ipiv, info = PureBLAS.gbtrf!(kl, ku, n, gbpack(A, kl, ku))
    @test iszero(info)
    b = randn(T, n)
    for (t, op) in (('N', identity), ('T', transpose), ('C', adjoint))
        x = PureBLAS.gbtrs!(t, kl, ku, n, AB, ipiv, copy(b))
        @test x ≈ op(A) \ b
        @test PureBLAS.gbtrs!(lowercase(t), kl, ku, n, AB, ipiv, copy(b)) == x
    end
    bb = copy(b)
    @test_throws ArgumentError PureBLAS.gbtrs!('X', kl, ku, n, AB, ipiv, bb)
    @test_throws ArgumentError PureBLAS.gbtrs!('N', -1, ku, n, AB, ipiv, bb)
    @test_throws ArgumentError PureBLAS.gbtrs!('N', kl, -1, n, AB, ipiv, bb)
    @test_throws DimensionMismatch PureBLAS.gbtrs!('N', kl, ku, n, AB[1:(kl + ku + 1), :], ipiv, bb)
    @test_throws DimensionMismatch PureBLAS.gbtrs!('N', kl, ku, n, AB, ipiv[1:(n - 1)], bb)
    @test_throws DimensionMismatch PureBLAS.gbtrs!('N', kl, ku, n, AB, ipiv, zeros(T, n - 1))
    @test_throws DimensionMismatch PureBLAS.gbtrs!('N', kl, ku, n, AB, ipiv, zeros(T, n + 1, 2))
    @test bb == b

    # ── gttrs! ──
    dl = randn(T, n - 1); d = randn(T, n) .+ 6; du = randn(T, n - 1)
    Tri = Matrix(Tridiagonal(dl, d, du))
    fdl = copy(dl); fd = copy(d); fdu = copy(du); du2 = zeros(T, n - 2); ip = zeros(Int, n)
    PureBLAS.gttrf!(fdl, fd, fdu, du2, ip)
    for (t, op) in (('N', identity), ('T', transpose), ('C', adjoint))
        x = PureBLAS.gttrs!(t, fdl, fd, fdu, du2, ip, copy(b))
        @test x ≈ op(Tri) \ b
        @test PureBLAS.gttrs!(lowercase(t), fdl, fd, fdu, du2, ip, copy(b)) == x
    end
    @test_throws ArgumentError PureBLAS.gttrs!('X', fdl, fd, fdu, du2, ip, bb)
    @test_throws DimensionMismatch PureBLAS.gttrs!('N', fdl[1:(n - 2)], fd, fdu, du2, ip, bb)
    @test_throws DimensionMismatch PureBLAS.gttrs!('N', fdl, fd, fdu[1:(n - 2)], du2, ip, bb)
    @test_throws DimensionMismatch PureBLAS.gttrs!('N', fdl, fd, fdu, du2[1:(n - 3)], ip, bb)
    @test_throws DimensionMismatch PureBLAS.gttrs!('N', fdl, fd, fdu, du2, ip[1:(n - 1)], bb)
    @test_throws DimensionMismatch PureBLAS.gttrs!('N', fdl, fd, fdu, du2, ip, zeros(T, n - 1))
    @test bb == b

    # ── sytrs! / hetrs! ──
    S = randn(T, n, n); S = S + transpose(S); ips = zeros(Int, n)
    @test iszero(PureBLAS.sytrf!(S, ips))
    @test_throws DimensionMismatch PureBLAS.sytrs!(S, Int[], bb)
    @test_throws DimensionMismatch PureBLAS.sytrs!(S, ips[1:(n - 1)], bb)
    @test_throws DimensionMismatch PureBLAS.hetrs!(S, Int[], bb)
    @test bb == b

    # ── pbtrf! / pbtrs! / pttrs! ──
    @test_throws ArgumentError PureBLAS.pbtrf!(Matrix{Float64}(undef, 0, 5))
    @test_throws ArgumentError PureBLAS.pbtrf!(ones(2, 5); kd = -1)
    rb = ones(5)
    @test_throws DimensionMismatch PureBLAS.pbtrs!(ones(2, 5), rb; kd = 3)
    @test_throws ArgumentError PureBLAS.pbtrs!(ones(2, 5), rb; kd = -1)
    @test_throws DimensionMismatch PureBLAS.pbtrs!(ones(2, 5), ones(4))
    @test_throws DimensionMismatch PureBLAS.pttrs!(ones(5), ones(3), rb)
    @test_throws DimensionMismatch PureBLAS.pttrs!(ones(5), ones(4), ones(4))
    @test rb == ones(5)
end

@testitem "edge banded: a dual pivot with value 0 is a zero pivot, whatever its partials" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    D1(v, p) = ForwardDiff.Dual(v, p)                 # one partial
    D3(v, p) = ForwardDiff.Dual(v, p, 2p, -p)         # three partials
    @testset "$(mk === D1 ? 1 : 3) partials, seed $p" for mk in (D1, D3), p in (1.0, -1.0)
        z = mk(0.0, p); o = mk(1.0, 0.0); zz = mk(0.0, 0.0)
        TD = typeof(z)
        # Value matrix [0 1; 0 1]: column 1 is zero, so the first pivot is zero.
        @test_throws SingularException(1) PureBLAS.gtsv!([zz], [z, o], [o], [o, o])
        @test_throws SingularException(1) PureBLAS.gttrf!([zz], [z, o], [o], TD[], zeros(Int, 2))
        @test_throws SingularException(1) PureBLAS.gtsv!(TD[], [z], TD[], [o])
        for uplo in ('L', 'U')
            @test PureBLAS.sytrf!(fill(z, 1, 1), [0]; uplo) == 1
            @test PureBLAS.hetrf!(fill(z, 1, 1), [0]; uplo) == 1
            @test_throws SingularException(1) PureBLAS.sysv!(uplo, fill(z, 1, 1), [o])
            @test_throws PosDefException(1) PureBLAS.pbtrf!(fill(z, 1, 1); uplo)
            @test_throws PosDefException(1) PureBLAS.pptrf!([z]; uplo)
            # The second pivot of [1 1; 1 1] is exactly zero.
            @test_throws PosDefException(2) PureBLAS.pptrf!([o, o, mk(1.0, p)]; uplo)
        end
        @test PureBLAS.gbtrf!(0, 0, 1, fill(z, 1, 1), [0])[3] == 1
        @test PureBLAS.pttrf!([z], TD[])[3] == 1
        @test PureBLAS.pttrf!([o, mk(1.0, p)], [o])[3] == 2
        @test PureBLAS.ptsv!([z], TD[], [o])[4] == 1
    end
end

@testitem "edge banded: dual pivoting follows the values, and the derivatives are right" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    # A(t) = V + t·c·P for each partial scale c, so x = A⁻¹b has value V⁻¹b and partial -c·V⁻¹·P·x.
    mkdual(V, P, cs) = map((v, q) -> ForwardDiff.Dual(v, (cs .* q)...), V, P)
    val(X) = ForwardDiff.value.(X)
    par(X, k) = ForwardDiff.partials.(X, k)
    function check(x, V, P, b, cs)
        x0 = V \ b
        @test val(x) ≈ x0 rtol = 1.0e-10
        for (k, c) in enumerate(cs)
            @test par(x, k) ≈ -c .* (V \ (P * x0)) rtol = 1.0e-10
        end
        return nothing
    end
    function gbpack(A, kl, ku)
        m = size(A, 2); AB = zeros(eltype(A), 2kl + ku + 1, m)
        for j in 1:m, i in max(1, j - ku):min(m, j + kl)
            AB[kl + ku + 1 + i - j, j] = A[i, j]
        end
        return AB
    end
    b = [1.0, -2.0, 0.5]
    @testset "cs=$cs sgn=$sgn" for cs in ((1.0,), (1.0, 2.0, -1.0)), sgn in (1.0, -1.0)
        bd = mkdual(b, zero(b), cs)

        # sytrf/sysv on a hollow matrix: zero-valued diagonal, magnitudes tied in every column.
        H = [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0]
        P = sgn .* [1.0 1.0 2.0; 1.0 -1.0 1.0; 2.0 1.0 3.0]
        for uplo in ('L', 'U')
            ipf = zeros(Int, 3); Hf = copy(H)
            @test iszero(PureBLAS.sytrf!(Hf, ipf; uplo))
            ipd = zeros(Int, 3); Hd = mkdual(H, P, cs)
            @test iszero(PureBLAS.sytrf!(Hd, ipd; uplo))
            @test ipd == ipf
            tri = uplo == 'L' ? tril : triu
            @test tri(val(Hd)) ≈ tri(Hf)
            check(PureBLAS.sytrs!(Hd, ipd, copy(bd); uplo), H, P, b, cs)
            check(PureBLAS.sysv!(uplo, mkdual(H, P, cs), copy(bd))[3], H, P, b, cs)
        end

        # gbtrf: rows 1 and 2 tie in column 1.
        V = [1.0 2.0 0.0; 1.0 1.0 2.0; 0.0 1.0 1.0]
        Pb = sgn .* [0.0 1.0 0.0; 3.0 1.0 1.0; 0.0 2.0 1.0]
        _, ipf, info = PureBLAS.gbtrf!(1, 1, 3, gbpack(V, 1, 1))
        @test iszero(info)
        ABd, ipd, info = PureBLAS.gbtrf!(1, 1, 3, gbpack(mkdual(V, Pb, cs), 1, 1))
        @test iszero(info)
        @test ipd == ipf
        check(PureBLAS.gbtrs!('N', 1, 1, 3, ABd, ipd, copy(bd)), V, Pb, b, cs)

        # gttrf: d[1] and dl[1] tie.
        dl = [1.0, 1.0]; d = [1.0, 3.0, 1.0]; du = [1.0, 1.0]
        pl = sgn .* [5.0, 0.0]; pd = sgn .* [0.0, 1.0, 0.0]; pu = sgn .* [1.0, 1.0]
        Vt = Matrix(Tridiagonal(dl, d, du)); Pt = Matrix(Tridiagonal(pl, pd, pu))
        ipf = zeros(Int, 3)
        PureBLAS.gttrf!(copy(dl), copy(d), copy(du), zeros(1), ipf)
        ddl = mkdual(dl, pl, cs); dd = mkdual(d, pd, cs); ddu = mkdual(du, pu, cs)
        du2 = zeros(eltype(dd), 1); ipd = zeros(Int, 3)
        PureBLAS.gttrf!(ddl, dd, ddu, du2, ipd)
        @test ipd == ipf
        check(PureBLAS.gttrs!('N', ddl, dd, ddu, du2, ipd, copy(bd)), Vt, Pt, b, cs)

        # gtsv with a zero-valued leading diagonal entry (forces an interchange).
        d0 = [0.0, 2.0, 1.0]
        V0 = Matrix(Tridiagonal(dl, d0, du))
        x = PureBLAS.gtsv!(mkdual(dl, pl, cs), mkdual(d0, pd, cs), mkdual(du, pu, cs), copy(bd))
        check(x, V0, Pt, b, cs)
    end
end

@testitem "edge banded: vector and strided right-hand sides, nothing written outside them" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!("edge banded rhs shapes")
    n = 12
    @testset "$T" for T in (Float64, ComplexF64)
        R = real(T)
        b = randn(T, n)
        # pbtrs: Hermitian positive definite band, kd = 2, lower storage.
        kd = 2
        ABp = zeros(T, kd + 1, n)
        for j in 1:n
            ABp[1, j] = 8
            for i in 1:min(kd, n - j)
                ABp[1 + i, j] = randn(T) * R(0.3)
            end
        end
        Fp = PureBLAS.pbtrf!(copy(ABp))
        # pptrs: dense Hermitian positive definite, lower packed.
        M = randn(T, n, n); M = M * M' + n * I
        AP = PureBLAS.pptrf!([M[i, j] for j in 1:n for i in j:n])
        # gttrs: tridiagonal LU.
        dl = randn(T, n - 1); d = randn(T, n) .+ 6; du = randn(T, n - 1)
        du2 = zeros(T, n - 2); ip = zeros(Int, n)
        PureBLAS.gttrf!(dl, d, du, du2, ip)
        # pttrs: Hermitian positive definite tridiagonal.
        pd = fill(R(4), n); pe = randn(T, n - 1) .* R(0.3)
        PureBLAS.pttrf!(pd, pe)
        # gbtrs: band LU, kl = 2, ku = 1.
        kl = 2; ku = 1
        ABg = zeros(T, 2kl + ku + 1, n)
        for j in 1:n, i in max(1, j - ku):min(n, j + kl)
            ABg[kl + ku + 1 + i - j, j] = i == j ? T(8) : randn(T)
        end
        ABg, ipg, _ = PureBLAS.gbtrf!(kl, ku, n, ABg)
        # sytrs: symmetric indefinite.
        S = randn(T, n, n); S = S + transpose(S); ips = zeros(Int, n)
        PureBLAS.sytrf!(S, ips)

        solvers = (
            ("pbtrs", x -> PureBLAS.pbtrs!(Fp, x)),
            ("pptrs", x -> PureBLAS.pptrs!(AP, x)),
            ("gttrs", x -> PureBLAS.gttrs!('N', dl, d, du, du2, ip, x)),
            ("pttrs", x -> PureBLAS.pttrs!(pd, pe, x)),
            ("gbtrs", x -> PureBLAS.gbtrs!('N', kl, ku, n, ABg, ipg, x)),
            ("sytrs", x -> PureBLAS.sytrs!(S, ips, x)),
        )
        @testset "$(sv[1])" for sv in solvers
            solve! = sv[2]
            xm = solve!(reshape(copy(b), n, 1))
            xv = copy(b)
            @test solve!(xv) === xv
            @test xv ≈ vec(xm)
            # A view with a row step: the gaps between its elements must not change.
            buf = fill(T(9), 2n); w = view(buf, 1:2:(2n)); w .= b
            @test solve!(w) === w
            @test w ≈ xv
            @test all(==(T(9)), view(buf, 2:2:(2n)))
            # A matrix view with a row step, guard rows and a guard column.
            big = fill(T(9), 2n + 1, 3); wm = view(big, 2:2:(2n), 1:2); wm .= b
            solve!(wm)
            @test wm[:, 1] ≈ xv
            @test wm[:, 2] ≈ xv
            @test all(==(T(9)), view(big, 1:2:(2n + 1), :))
            @test all(==(T(9)), view(big, :, 3))
        end

        # A vector right-hand side allocates nothing.
        a1(F, x) = @allocated PureBLAS.pbtrs!(F, x)
        a2(F, x) = @allocated PureBLAS.pptrs!(F, x)
        a3(dl, d, du, du2, ip, x) = @allocated PureBLAS.gttrs!('N', dl, d, du, du2, ip, x)
        a4(pd, pe, x) = @allocated PureBLAS.pttrs!(pd, pe, x)
        a5(kl, ku, n, AB, ip, x) = @allocated PureBLAS.gbtrs!('N', kl, ku, n, AB, ip, x)
        xb = copy(b)
        a1(Fp, xb); xb .= b; @test iszero(a1(Fp, xb))
        a2(AP, xb); xb .= b; @test iszero(a2(AP, xb))
        a3(dl, d, du, du2, ip, xb); xb .= b; @test iszero(a3(dl, d, du, du2, ip, xb))
        a4(pd, pe, xb); xb .= b; @test iszero(a4(pd, pe, xb))
        a5(kl, ku, n, ABg, ipg, xb); xb .= b; @test iszero(a5(kl, ku, n, ABg, ipg, xb))
    end
end

@testitem "edge banded: sytri!/hetri! on a matrix without strided storage" begin
    using PureBLAS, LinearAlgebra, Random
    # The first pivot step interchanges rows 1 and n (n and 1 for 'U'), so the inverse has to swap a
    # crossing strip of n-2 elements.
    @testset "n=$n uplo=$uplo" for n in (6, 40), uplo in ('L', 'U')
        Random.seed!("sytri index view n=$n")
        S = randn(n, n) .* 0.3; S = S + S'
        S[1, 1] = 1.0e-3; S[n, 1] = S[1, n] = 10.0; S[n, n] = 100.0
        uplo == 'U' && (S = S[n:-1:1, n:-1:1])
        for inv! in (PureBLAS.sytri!, PureBLAS.hetri!)
            store = copy(S)
            A = view(store, collect(1:n), collect(1:n))
            ip = zeros(Int, n)
            @test iszero(PureBLAS.sytrf!(A, ip; uplo))
            @test (uplo == 'L' ? ip[1] : ip[n]) == (uplo == 'L' ? n : 1)
            @test inv!(A, ip; uplo) === A
            X = uplo == 'L' ? Matrix(Symmetric(store, :L)) : Matrix(Symmetric(store, :U))
            @test maximum(abs, X * S - I) < 1.0e-8
        end
    end
end

@testitem "edge banded: failure index of pbtrf!/pptrf!/pttrf!, padded band storage, pttrs 'U'" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA

    # ── pbtrf!: the first non-positive pivot, below and above the blocked crossover ──
    n = 150; j0 = 97
    @testset "pbtrf $T uplo=$uplo kd=$kd" for T in (Float64, ComplexF64), uplo in ('L', 'U'), kd in (2, 40, 64)
        Random.seed!("edge pbtrf info T=$T uplo=$uplo kd=$kd")
        R = real(T)
        dg = uplo == 'L' ? 1 : kd + 1                  # row of the diagonal
        AB = zeros(T, kd + 1, n)
        for j in 1:n
            AB[dg, j] = 2kd + 4 + abs(randn(R))
            if uplo == 'L'
                for i in 1:min(kd, n - j)
                    AB[1 + i, j] = randn(T) * R(0.3)
                end
            else
                for i in 1:min(kd, j - 1)
                    AB[kd + 1 - i, j] = randn(T) * R(0.3)
                end
            end
        end
        bad = copy(AB); bad[dg, j0] = -1000
        @test_throws PosDefException(j0) PureBLAS.pbtrf!(bad; uplo, kd)

        # Storage with more than kd+1 rows: the extra rows are neither read nor written.
        F = PureBLAS.pbtrf!(copy(AB); uplo, kd)
        pad = [AB; fill(T(7), 3, n)]
        Fp = PureBLAS.pbtrf!(pad; uplo, kd)
        @test Fp[1:(kd + 1), :] ≈ F rtol = 1.0e-10
        @test all(==(T(7)), view(Fp, (kd + 2):(kd + 4), :))
        b = randn(T, n)
        x = PureBLAS.pbtrs!(F, copy(b); uplo, kd)
        @test PureBLAS.pbtrs!(Fp, copy(b); uplo, kd) ≈ x rtol = 1.0e-10
        @test PureBLAS.pbtrs!(Fp, reshape(copy(b), n, 1); uplo, kd) ≈ x rtol = 1.0e-10
    end

    # ── pptrf!: the short-column path (n = 5) and the unpacked path (n = 40) ──
    @testset "pptrf $T uplo=$uplo n=$(mj[1])" for T in (Float64, ComplexF64), uplo in ('L', 'U'), mj in ((5, 3), (40, 23))
        m, jb = mj
        Random.seed!("edge pptrf info T=$T n=$m")
        M = randn(T, m, m); M = M * M' + m * I
        M[jb, jb] = -1000
        AP = uplo == 'L' ? [M[i, j] for j in 1:m for i in j:m] : [M[i, j] for j in 1:m for i in 1:j]
        @test_throws PosDefException(jb) PureBLAS.pptrf!(AP; uplo)
    end

    # ── pttrf!: sizes that cross the pivot-check block, and the failure index at its boundaries ──
    blk = PureBLAS._pt_blk(Float64, Float64)
    m = 3blk + 7
    d = fill(4.0, m); e = fill(1.0, m - 1)
    d1 = copy(d); e1 = copy(e)
    @test iszero(PureBLAS.pttrf!(d1, e1)[3])
    dr = copy(d); er = copy(e); LA.pttrf!(dr, er)
    @test d1 ≈ dr
    @test e1 ≈ er
    for jb in (1, 2, blk, blk + 1, blk + 2, 2blk + 1, m)
        db = copy(d); db[jb] = -5.0
        @test PureBLAS.pttrf!(copy(db), copy(e))[3] == jb
        @test PureBLAS.ptsv!(db, copy(e), ones(m))[4] == jb
    end
    # Real D with complex E.
    dc = fill(4.0, 50); ec = fill(1.0 + 1.0im, 49); dc[31] = -5.0
    @test PureBLAS.pttrf!(dc, ec)[3] == 31

    # ── pttrs! with uplo = 'U' on complex data: E is the superdiagonal ──
    Random.seed!("edge pttrs upper")
    k = 9
    dv = fill(4.0, k); ev = randn(ComplexF64, k - 1) .* 0.4
    AU = Matrix(Tridiagonal(conj.(ev), complex.(dv), ev))      # A[i,i+1] = ev[i]
    AL = Matrix(Tridiagonal(ev, complex.(dv), conj.(ev)))      # A[i+1,i] = ev[i]
    df = copy(dv); ef = copy(ev)
    @test iszero(PureBLAS.pttrf!(df, ef)[3])
    B = randn(ComplexF64, k, 2)
    @test PureBLAS.pttrs!(df, ef, copy(B); uplo = 'U') ≈ AU \ B
    @test PureBLAS.pttrs!(df, ef, copy(B); uplo = 'L') ≈ AL \ B
    @test PureBLAS.pttrs!(df, ef, B[:, 1]; uplo = 'U') ≈ AU \ B[:, 1]
    @test PureBLAS.ptsv!(copy(dv), copy(ev), copy(B); uplo = 'U')[3] ≈ AU \ B
end
