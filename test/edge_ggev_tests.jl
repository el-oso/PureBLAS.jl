# Edge cases of the generalized eigenvalue and generalized SVD routines: failure status, argument
# checks, option letters, empty input, extreme scaling and dual numbers.

@testitem "ggev/gges: a failed QZ iteration throws LAPACKException" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    n = 3
    for T in (Float64, ComplexF64)
        A0 = fill(T(NaN), n, n); B0 = Matrix{T}(I, n, n)
        for jobvr in ('N', 'V')
            @test_throws LAPACKException P.ggev!('N', jobvr, copy(A0), copy(B0))
        end
        @test_throws LAPACKException P.gges!('V', 'V', copy(A0), copy(B0))
        vl = zeros(T, n, n); vr = zeros(T, n, n); be = ones(T, n)
        if T <: Real
            @test_throws LAPACKException P.ggev!('N', 'V', copy(A0), copy(B0), zeros(n), zeros(n), be, vl, vr)
            @test_throws LAPACKException P.gges!('V', 'V', copy(A0), copy(B0), zeros(ComplexF64, n), be, vl, vr)
        else
            @test_throws LAPACKException P.ggev!('N', 'V', copy(A0), copy(B0), zeros(T, n), be, vl, vr)
            @test_throws LAPACKException P.gges!('V', 'V', copy(A0), copy(B0), zeros(T, n), be, vl, vr)
        end
        # The status-returning internals report the same failure as a LAPACK info in 1:n+1.
        @test 1 <= P._ggev_run!('N', 'N', copy(A0), copy(B0))[end] <= n + 1
        @test 1 <= P._gges_run!(copy(A0), copy(B0))[end] <= n + 1
    end
    # A healthy pencil reports info = 0 through the same internals.
    A = [2.0 1.0; 0.0 3.0]; B = [1.0 0.0; 0.0 1.0]
    @test iszero(P._ggev_run!('N', 'V', copy(A), copy(B))[end])
    @test iszero(P._gges_run!(copy(A), copy(B))[end])
end

@testitem "ggev/gges in-place: wrong-size outputs are rejected before any write" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(11)
    n = 4
    for T in (Float64, ComplexF64)
        A = randn(rng, T, n, n); B = randn(rng, T, n, n); A0 = copy(A); B0 = copy(B)
        small = zeros(T, 2, 2); big = zeros(T, n + 1, n + 1); ok = zeros(T, n, n); ok2 = zeros(T, n, n)
        be = zeros(T, n)
        if T <: Real
            ar = zeros(n); ai = zeros(n); alc = zeros(ComplexF64, n)
            @test_throws DimensionMismatch P.ggev!('N', 'V', A, B, ar, ai, be, ok, small)
            @test_throws DimensionMismatch P.ggev!('N', 'V', A, B, ar, ai, be, ok, big)
            @test_throws DimensionMismatch P.ggev!('N', 'V', A, B, zeros(n - 1), ai, be, ok, ok2)
            @test_throws DimensionMismatch P.gges!('V', 'V', A, B, alc, be, ok, small)
            @test_throws DimensionMismatch P.gges!('V', 'V', A, B, alc, be, small, ok)
            @test_throws DimensionMismatch P.gges!('V', 'V', A, B, alc, be, big, ok)
            @test_throws DimensionMismatch P.gges!('V', 'V', A, B, alc, zeros(n + 1), ok, ok2)
            # alphar/alphai/beta are three separate outputs
            @test_throws ArgumentError P.ggev!('N', 'N', A, B, ar, ar, be, ok, ok2)
            @test_throws ArgumentError P.ggev!('N', 'N', A, B, ar, ai, ar, ok, ok2)
        else
            al = zeros(T, n)
            @test_throws DimensionMismatch P.ggev!('N', 'V', A, B, al, be, ok, small)
            @test_throws DimensionMismatch P.ggev!('N', 'V', A, B, al, be, ok, big)
            @test_throws DimensionMismatch P.gges!('V', 'V', A, B, al, be, ok, small)
            @test_throws DimensionMismatch P.gges!('V', 'V', A, B, al, be, small, ok)
            @test_throws ArgumentError P.ggev!('N', 'N', A, B, al, al, ok, ok2)
        end
        @test A == A0 && B == B0
        @test_throws ArgumentError P.gges!('X', 'V', copy(A), copy(B))
        @test_throws ArgumentError P.gges!('V', 'v', copy(A), copy(B))
        @test_throws ArgumentError P.ggev!('N', 'v', copy(A), copy(B))
        @test_throws ArgumentError P.ggev!('n', 'N', copy(A), copy(B))
    end
end

@testitem "ggev/gges in-place: results, an ignored vl, and a view as output" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(12)
    n = 7
    key(z) = (round(real(z), sigdigits = 8), round(imag(z), sigdigits = 8))
    A = randn(rng, n, n); B = randn(rng, n, n)
    ar, ai, be, _, vr = P.ggev!('N', 'V', copy(A), copy(B))
    # `vl` is never referenced, so it may be any matrix, including `vr` itself.
    ar2 = zeros(n); ai2 = zeros(n); be2 = zeros(n); vr2 = zeros(n, n)
    P.ggev!('N', 'V', copy(A), copy(B), ar2, ai2, be2, vr2, vr2)
    @test ar2 ≈ ar && ai2 ≈ ai && be2 ≈ be && vr2 ≈ vr
    # With jobvr = 'N' the eigenvector buffer is not referenced either.
    ar3 = zeros(n); ai3 = zeros(n); be3 = zeros(n); none = zeros(0, 0)
    P.ggev!('N', 'N', copy(A), copy(B), ar3, ai3, be3, none, none)
    λ = sort(complex.(ar, ai) ./ be, by = key)
    @test norm(sort(complex.(ar3, ai3) ./ be3, by = key) - λ) < 1.0e-10 * norm(λ)
    # A view as `vr`: the surrounding memory is untouched.
    frame = fill(7.0, n + 2, n + 2); vrv = view(frame, 2:(n + 1), 2:(n + 1))
    ar4 = zeros(n); ai4 = zeros(n); be4 = zeros(n)
    P.ggev!('N', 'V', copy(A), copy(B), ar4, ai4, be4, none, vrv)
    @test vrv ≈ vr && ar4 ≈ ar
    @test all(==(7.0), frame[1, :]) && all(==(7.0), frame[end, :])
    @test all(==(7.0), frame[:, 1]) && all(==(7.0), frame[:, end])

    for T in (Float64, ComplexF64)
        A = randn(rng, T, n, n); B = randn(rng, T, n, n)
        S = copy(A); Pm = copy(B); al = zeros(complex(T), n); bt = zeros(T, n)
        Q = zeros(T, n, n); Z = zeros(T, n, n)
        P.gges!('V', 'V', S, Pm, al, bt, Q, Z)
        @test norm(Q * S * Z' - A) < 1.0e-11 * norm(A)
        @test norm(Q * Pm * Z' - B) < 1.0e-11 * norm(B)
        @test norm(Q' * Q - I) < 1.0e-12 && norm(Z' * Z - I) < 1.0e-12
        @test norm(tril(Pm, -1)) < 1.0e-12 * norm(B)
    end
    # Empty pencil: quick return with empty outputs.
    r = P.ggev!('N', 'V', zeros(0, 0), zeros(0, 0))
    @test isempty(r[1]) && isempty(r[3]) && size(r[5]) == (0, 0)
    @test isempty(P.gges!('V', 'V', zeros(0, 0), zeros(0, 0))[3])
end

@testitem "gghrd/hgeqz/tgevc: direct calls reduce, iterate and back-substitute" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(13)
    n = 8
    for T in (Float64, ComplexF64)
        A0 = randn(rng, T, n, n); B0 = triu(randn(rng, T, n, n)) + n * I
        H = copy(A0); Tm = copy(B0); Q = zeros(T, n, n); Z = zeros(T, n, n)
        P.gghrd!('I', 'I', H, Tm, Q, Z)
        @test norm(Q * H * Z' - A0) < 1.0e-12 * norm(A0)
        @test norm(Q * Tm * Z' - B0) < 1.0e-12 * norm(B0)
        @test all(iszero, [H[i, j] for j in 1:n for i in (j + 2):n])
        @test all(iszero, [Tm[i, j] for j in 1:n for i in (j + 1):n])
        al = zeros(complex(T), n); be = zeros(T, n)
        @test iszero(P.hgeqz!('S', 'V', 'V', H, Tm, al, be, Q, Z))
        @test norm(Q * H * Z' - A0) < 1.0e-11 * norm(A0)
        @test norm(Q * Tm * Z' - B0) < 1.0e-11 * norm(B0)
    end
    # tgevc! howmny = 'A' on a triangular pencil: (P[j,j]·S − S[j,j]·P)·x_j = 0.
    for T in (Float64, ComplexF64)
        S = triu(randn(rng, T, n, n)); Pm = triu(randn(rng, T, n, n)) + n * I
        VR = zeros(T, n, n)
        if T <: Complex                       # ztgevc requires a real diagonal in P, as hgeqz! returns it
            @test_throws ArgumentError P.tgevc!('R', 'A', S, Pm, zeros(T, 0, 0), VR)
            Pm[diagind(Pm)] .= real.(diag(Pm))
        end
        @test iszero(P.tgevc!('R', 'A', S, Pm, zeros(T, 0, 0), VR))
        for j in 1:n
            x = VR[:, j]
            @test norm(x) > 0
            @test norm((Pm[j, j] * S - S[j, j] * Pm) * x) < 1.0e-10 * norm(S) * norm(Pm) * norm(x)
        end
    end
    # Empty pencil: reference quick returns.
    e = zeros(0, 0); ec = zeros(ComplexF64, 0, 0)
    @test iszero(P.tgevc!('R', 'A', e, e, e, e))
    @test iszero(P.tgevc!('R', 'B', ec, ec, ec, ec))
    @test iszero(P.hgeqz!('S', 'I', 'I', e, e, ComplexF64[], Float64[], e, e))
    @test P.gghrd!('I', 'I', e, e, e, e) == (e, e)
end

@testitem "gghrd/hgeqz/tgevc: sizes, ilo/ihi and option letters are validated" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(14)
    n = 4
    for T in (Float64, ComplexF64)
        A = triu(randn(rng, T, n, n), -1); B = triu(randn(rng, T, n, n)) + n * I
        A0 = copy(A); B0 = copy(B)
        Q = zeros(T, n, n); Z = zeros(T, n, n); small = zeros(T, 2, 2)
        al = zeros(complex(T), n); be = zeros(T, n)

        @test_throws DimensionMismatch P.gghrd!('I', 'I', A, B, small, Z)
        @test_throws DimensionMismatch P.gghrd!('N', 'V', A, B, Q, small)
        @test_throws DimensionMismatch P.gghrd!('N', 'N', A, zeros(T, n, n + 1), Q, Z)
        @test_throws DimensionMismatch P.gghrd!('N', 'N', zeros(T, n, n + 1), B, Q, Z)
        @test_throws ArgumentError P.gghrd!('N', 'N', A, B, Q, Z; ihi = n + 1)
        @test_throws ArgumentError P.gghrd!('N', 'N', A, B, Q, Z; ilo = 0)
        @test_throws ArgumentError P.gghrd!('N', 'N', A, B, Q, Z; ilo = 3, ihi = 1)
        @test_throws ArgumentError P.gghrd!('i', 'I', A, B, Q, Z)
        @test_throws ArgumentError P.gghrd!('I', 'X', A, B, Q, Z)
        @test_throws "compq" P.gghrd!('i', 'I', A, B, Q, Z)

        @test_throws DimensionMismatch P.hgeqz!('S', 'V', 'V', A, B, al, be, small, Z)
        @test_throws DimensionMismatch P.hgeqz!('S', 'N', 'I', A, B, al, be, Q, small)
        @test_throws DimensionMismatch P.hgeqz!('E', 'N', 'N', A, small, al, be, Q, Z)
        @test_throws DimensionMismatch P.hgeqz!('E', 'N', 'N', A, B, al[1:(n - 1)], be, Q, Z)
        @test_throws DimensionMismatch P.hgeqz!('E', 'N', 'N', A, B, al, be[1:(n - 1)], Q, Z)
        @test_throws ArgumentError P.hgeqz!('E', 'N', 'N', A, B, al, be, Q, Z; ihi = n + 1)
        @test_throws ArgumentError P.hgeqz!('E', 'N', 'N', A, B, al, be, Q, Z; ilo = 0)
        @test_throws ArgumentError P.hgeqz!('s', 'N', 'N', A, B, al, be, Q, Z)
        @test_throws ArgumentError P.hgeqz!('S', 'n', 'N', A, B, al, be, Q, Z)
        @test_throws "job" P.hgeqz!('s', 'N', 'N', A, B, al, be, Q, Z)

        @test_throws DimensionMismatch P.tgevc!('R', 'B', A, B, Q, small)
        @test_throws DimensionMismatch P.tgevc!('R', 'A', A, small, Q, Z)
        @test_throws ArgumentError P.tgevc!('r', 'A', A, B, Q, Z)

        # Every check runs before the first write.
        @test A == A0 && B == B0 && all(iszero, Q) && all(iszero, Z) && all(iszero, small)
    end
end

@testitem "tgsen: a rejected swap is LAPACKException(1), and m counts whole 2×2 blocks" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    # A NaN makes both stability thresholds NaN, so the swap is rejected.
    for T in (Float64, ComplexF64)
        S = T[1 NaN; 0 2]; Tm = Matrix{T}(I, 2, 2); Q = Matrix{T}(I, 2, 2); Z = Matrix{T}(I, 2, 2)
        @test_throws LAPACKException P.tgsen!([0, 1], copy(S), copy(Tm), copy(Q), copy(Z))
        al = zeros(complex(T), 2); be = zeros(T, 2)
        @test_throws LAPACKException P.tgsen!([0, 1], copy(S), copy(Tm), copy(Q), copy(Z), al, be)
        # The status form leaves the pair where the rejected swap found it and still sets alpha/beta.
        S2 = copy(S); T2 = copy(Tm); Q2 = copy(Q); Z2 = copy(Z)
        fill!(al, 0); fill!(be, 0)
        @test P._tgsen_info!([0, 1], S2, T2, Q2, Z2, al, be) == (1, 1)
        @test S2[1, 1] == 1 && S2[2, 2] == 2 && iszero(S2[2, 1]) && T2 == Tm && Q2 == Q && Z2 == Z
        @test al == [1, 2] && be == [1, 1]
    end

    # One row of a complex-conjugate pair selected: the whole block is selected, m = 2.
    S0 = [1.0 2.0; -2.0 1.0]; T0 = [1.0 0.0; 0.0 1.0]; E = [1.0 0.0; 0.0 1.0]
    for (sel, m) in (([1, 0], 2), ([0, 1], 2), ([1, 1], 2), ([0, 0], 0))
        al = zeros(ComplexF64, 2); be = zeros(2)
        S = copy(S0)
        @test P._tgsen_info!(sel, S, copy(T0), copy(E), copy(E), al, be) == (0, m)
        @test S == S0
        @test !iszero(imag(al[1])) && al[2] ≈ conj(al[1])
    end
    for (sel, m) in (([true, false, true], 2), ([false, true, false], 1), ([false, false, false], 0))
        C = ComplexF64[1 2 3; 0 4 5; 0 0 6]; Ei = Matrix{ComplexF64}(I, 3, 3)
        al = zeros(ComplexF64, 3); be = zeros(ComplexF64, 3)
        @test P._tgsen_info!(sel, C, copy(Ei), copy(Ei), copy(Ei), al, be) == (0, m)
    end

    # Native reorder across a 2×2 block: the selected real eigenvalue moves to the top.
    S0 = [1.0 2.0 0.5; -2.0 1.0 0.25; 0.0 0.0 3.0]; T0 = Matrix{Float64}(I, 3, 3)
    S = copy(S0); Tm = copy(T0); Q = Matrix{Float64}(I, 3, 3); Z = Matrix{Float64}(I, 3, 3)
    al = zeros(ComplexF64, 3); be = zeros(3)
    @test P._tgsen_info!([0, 0, 1], S, Tm, Q, Z, al, be) == (0, 1)
    @test abs(al[1] / be[1] - 3) < 1.0e-10
    @test norm(Q * S * Z' - S0) < 1.0e-10 && norm(Q * Tm * Z' - T0) < 1.0e-10
    @test abs(S[2, 1]) < 1.0e-12 && abs(S[3, 1]) < 1.0e-12
    Sb, Tb, alb, beb, Qb, Zb = P.tgsen!([0, 0, 1], copy(S0), copy(T0), Matrix{Float64}(I, 3, 3), Matrix{Float64}(I, 3, 3))
    @test Sb ≈ S && alb ≈ al && beb ≈ be
end

@testitem "generalized eigen/SVD helpers: norms and reflectors survive extreme scaling" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    for s in (1.0e200, 1.0e-200)
        @test P._qz_fnorm([3.0 0.0; 4.0 0.0] .* s, 1, 2) ≈ 5.0 * s
        @test P._qz_fnorm(ComplexF64[3.0 0.0; 4.0im 0.0] .* s, 1, 2) ≈ 5.0 * s
        @test P._tgs_f2norm(3.0 * s, 4.0 * s, 0.0, 0.0) ≈ 5.0 * s
        @test P._tgs_f2norm(complex(3.0 * s), 4.0im * s, 0.0im, 0.0im) ≈ 5.0 * s
    end
    @test iszero(P._qz_fnorm(zeros(2, 2), 1, 2))
    @test iszero(P._tgs_f2norm(0.0, 0.0, 0.0, 0.0))
    @test isnan(P._qz_fnorm([NaN 1.0; 1.0 1.0], 1, 2))
    @test P._qz_fnorm([1.0 2.0; 3.0 4.0], 1, 2) ≈ norm([1.0 2.0; 3.0 4.0])

    # A column of subnormal norm: τ and the reflector tail are scale-invariant, β scales.
    t = 2.0^-1040
    for T in (Float64, ComplexF64)
        y = T[3, 4]; τy = P._ggs_larfg!(y)
        x = T[3, 4] .* t; τx = P._ggs_larfg!(x)
        @test τx ≈ τy
        @test x[2] ≈ y[2]
        @test isapprox(x[1], y[1] * t; rtol = 1.0e-10)
    end

    # hgeqz! on a Hessenberg matrix whose squared entries overflow.
    rng = MersenneTwister(15)
    n = 6
    key(z) = (round(real(z), sigdigits = 6), round(imag(z), sigdigits = 6))
    H0 = triu(randn(rng, n, n), -1); T0 = triu(randn(rng, n, n)) + n * I
    function qzvals(s)
        al = zeros(ComplexF64, n); be = zeros(n); e = zeros(0, 0)
        info = P.hgeqz!('E', 'N', 'N', H0 .* s, copy(T0), al, be, e, e)
        return info, sort(al ./ be ./ s, by = key)
    end
    info1, λ1 = qzvals(1.0)
    infos, λs = qzvals(2.0^600)
    @test iszero(info1) && iszero(infos)
    @test norm(λs - λ1) < 1.0e-8 * norm(λ1)
end

@testitem "generalized eigen/SVD helpers: zero-valued duals keep finite values and partials" begin
    using PureBLAS, ForwardDiff
    using ForwardDiff: Dual, value, partials
    P = PureBLAS
    for np in (1, 3)
        d(v, p) = Dual{Nothing}(v, ntuple(i -> i == 1 ? p : 0.0, np)...)
        # ‖(0+ε, 3, 4+ε)‖ = 5, d/dε = 4/5; the zero-valued entry with a partial must not divide 0 by 0.
        for p0 in (1.0, -1.0)
            r = P._ggs_nrm2([d(0.0, p0), d(3.0, 0.0), d(4.0, 1.0)])
            @test value(r) ≈ 5.0
            @test partials(r)[1] ≈ 0.8
        end
        @test iszero(value(P._ggs_nrm2([d(0.0, 1.0), d(0.0, 0.0)])))

        w = P._lapy3(d(0.0, 1.0), d(0.0, 0.0), d(0.0, 0.0))
        @test iszero(value(w)) && !any(isnan, partials(w))
        w = P._lapy3(d(3.0, 1.0), d(4.0, 0.0), d(0.0, 0.0))
        @test value(w) ≈ 5.0 && partials(w)[1] ≈ 0.6
    end
end
