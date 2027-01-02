# Divide-and-conquer bidiagonal SVD (`bdsdc!`, src/lapack/svd_dc.jl) and the secular-equation root
# finders it shares with the symmetric tridiagonal divide and conquer (`_stedc!`, eigen_dc.jl).

@testmodule DCCases begin
    using LinearAlgebra, Random

    # (name, d, e) upper bidiagonal test matrices of order n.
    function bidiagonals(n::Int, rng)
        cases = Tuple{String, Vector{Float64}, Vector{Float64}}[]
        ne = max(n - 1, 0)
        push!(cases, ("random", randn(rng, n), randn(rng, ne)))
        push!(cases, ("clustered", 1.0 .+ 1.0e-10 .* randn(rng, n), 1.0e-10 .* randn(rng, ne)))
        push!(cases, ("two clusters", [isodd(i) ? 1.0 : 2.0 for i in 1:n] .+ 1.0e-13 .* randn(rng, n), 1.0e-7 .* randn(rng, ne)))
        g = 10.0 .^ range(0, -14; length = max(n, 2))[1:n]
        push!(cases, ("graded", g, 0.5 .* g[1:ne]))
        push!(cases, ("graded up", reverse(g), 0.5 .* reverse(g)[1:ne]))
        push!(cases, ("all equal", ones(n), ones(ne)))
        push!(cases, ("identity", ones(n), zeros(ne)))
        push!(cases, ("zero", zeros(n), zeros(ne)))
        push!(cases, ("zero diagonal", zeros(n), randn(rng, ne)))
        dz = randn(rng, n); ez = randn(rng, ne)
        for i in 3:7:n
            dz[i] = 0.0
        end
        push!(cases, ("zeros on the diagonal", dz, ez))
        es = randn(rng, ne)
        for i in 2:5:ne
            es[i] = 0.0
        end
        ne >= 1 && (es[ne] = 0.0)
        push!(cases, ("splitting", randn(rng, n), es))
        et = randn(rng, ne)
        for i in 4:9:ne
            et[i] = 1.0e-18
        end
        push!(cases, ("tiny couplings", randn(rng, n), et))
        push!(cases, ("Wilkinson type", [abs((n + 1) / 2 - i) for i in 1:n], ones(ne)))
        push!(cases, ("Wilkinson type, shifted", [abs((n + 1) / 2 - i) + 1.0 for i in 1:n], ones(ne)))
        push!(cases, ("negative entries", -abs.(randn(rng, n)), -abs.(randn(rng, ne))))
        return cases
    end

    bidiag(d, e) = Matrix(Bidiagonal(d, e, :U))

    # Runs `_bdsdc_core!` with base-case size `smlsiz` on fresh outputs.
    function solve(P, d0, e0, smlsiz)
        n = length(d0)
        d = copy(d0); e = copy(e0); L = fill(NaN, n, n); R = fill(NaN, n, n)
        ws = P.SVDWorkspace{Float64}(); P._svd_grow_dc!(ws, n)
        info = P._bdsdc_core!(d, e, L, R, ws, smlsiz)
        return info, d, e, L, R
    end

    # Residual and the two orthogonality errors, each divided by eps·n (and the residual by ‖B‖).
    function quality(d0, e0, d, L, R)
        n = length(d0)
        B = bidiag(d0, e0)
        nb = norm(B)
        res = norm(L * Diagonal(d) * R' - B)
        res = iszero(nb) ? res : res / nb
        u = eps(Float64) * max(n, 1)
        return res / u, norm(L' * L - I) / u, norm(R' * R - I) / u
    end
end

@testitem "bdsdc: residual, orthogonality and order over sizes and matrix types" setup = [DCCases] begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    rng = Random.MersenneTwister(2301)
    @testset "n=$n" for n in (1, 2, 3, 4, 7, 24, 25, 26, 27, 50, 51, 63, 64, 65, 100, 200, 500)
        @testset "$name" for (name, d0, e0) in DCCases.bidiagonals(n, rng)
            d = copy(d0); e = copy(e0); L = fill(NaN, n, n); R = fill(NaN, n, n)
            @test P.bdsdc!(d, e, L, R) === d
            @test e == e0
            @test issorted(d; rev = true) && all(>=(0), d)
            res, orthl, orthr = DCCases.quality(d0, e0, d, L, R)
            @test res <= 20
            @test orthl <= 20
            @test orthr <= 20
        end
    end
end

@testitem "bdsdc: deep trees (small base case) agree with dense svdvals" setup = [DCCases] begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    rng = Random.MersenneTwister(2302)
    # A base case of 3 rows makes every size from 4 up go through merges, including the 1-row and
    # 2-row children and both parities of every split.
    @testset "n=$n" for n in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 31, 32, 33, 40, 77, 130)
        @testset "$name" for (name, d0, e0) in DCCases.bidiagonals(n, rng)
            @testset "smlsiz=$s" for s in (3, 4, 7)
                info, d, e, L, R = DCCases.solve(P, d0, e0, s)
                @test iszero(info)
                @test issorted(d; rev = true) && all(>=(0), d)
                res, orthl, orthr = DCCases.quality(d0, e0, d, L, R)
                @test res <= 20
                @test orthl <= 20
                @test orthr <= 20
                ref = svdvals(DCCases.bidiag(d0, e0))
                @test maximum(abs, d .- ref) <= 20 * eps() * n * max(ref[1], floatmin())
            end
        end
    end
    @test_throws ArgumentError DCCases.solve(P, ones(5), ones(4), 2)
end

@testitem "bdsdc: singular values agree with the dqds route" setup = [DCCases] begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    rng = Random.MersenneTwister(2303)
    @testset "n=$n" for n in (2, 24, 26, 27, 50, 63, 64, 65, 100, 200, 500)
        @testset "$name" for (name, d0, e0) in DCCases.bidiagonals(n, rng)
            d = copy(d0); e = copy(e0); L = zeros(n, n); R = zeros(n, n)
            P.bdsdc!(d, e, L, R)
            dq = copy(d0); eq = copy(e0)
            infoq = P._dlasq1!(dq, eq, zeros(4 * n + 4), P._DqdsState())
            if iszero(infoq)
                # bdsdc is accurate to eps·‖B‖ in each value; dqds to high relative accuracy.
                @test maximum(abs, d .- dq) <= 20 * eps() * n * max(d[1], floatmin())
            else
                @test_skip "dqds did not converge on this matrix"
            end
        end
    end
end

@testitem "bdsdc: extreme scales" setup = [DCCases] begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    rng = Random.MersenneTwister(2304)
    @testset "n=$n" for n in (3, 26, 64, 150)
        d1 = randn(rng, n); e1 = randn(rng, n - 1)
        ref = svdvals(DCCases.bidiag(d1, e1))
        @testset "scale=$s" for s in (1.0e-310, 1.0e-300, 1.0e-160, 1.0e150, 1.0e300)
            d0 = s .* d1; e0 = s .* e1
            d = copy(d0); e = copy(e0); L = zeros(n, n); R = zeros(n, n)
            P.bdsdc!(d, e, L, R)
            # A subnormal entry carries about 14 digits at 1e-310, which bounds what can be asked.
            tol = s < floatmin() ? 1.0e-11 : 20 * eps() * n
            @test all(isfinite, d) && issorted(d; rev = true)
            @test maximum(abs, d ./ s .- ref) <= tol * ref[1]
            @test norm(L' * L - I) <= 20 * eps() * n
            @test norm(R' * R - I) <= 20 * eps() * n
            # residual formed on the unit-scale matrix, so that it neither overflows nor underflows
            @test norm(L * Diagonal(d ./ s) * R' - DCCases.bidiag(d1, e1)) <= tol * norm(ref)
        end
    end
    # largest entry near the overflow threshold, smallest subnormal
    n = 40
    d0 = [isodd(i) ? floatmax() / 4 : 1.0e-320 for i in 1:n]; e0 = fill(floatmax() / 8, n - 1)
    d = copy(d0); L = zeros(n, n); R = zeros(n, n)
    P.bdsdc!(d, copy(e0), L, R)
    @test all(isfinite, d) && issorted(d; rev = true)
    @test norm(L' * L - I) <= 20 * eps() * n
    @test norm(R' * R - I) <= 20 * eps() * n
end

@testitem "bdsdc: NaN and Inf end with info > 0" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    @testset "n=$n" for n in (1, 2, 10, 26, 64, 200)
        @testset "$what at $pos" for what in (NaN, Inf, -Inf), pos in (:d1, :dmid, :dn, :e1, :en)
            (pos in (:e1, :en)) && n == 1 && continue
            d = n == 1 ? [1.0] : collect(range(1.0, 2.0; length = n)); e = fill(0.5, n - 1)
            pos === :d1 && (d[1] = what)
            pos === :dmid && (d[(n + 1) ÷ 2] = what)
            pos === :dn && (d[n] = what)
            pos === :e1 && (e[1] = what)
            pos === :en && (e[n - 1] = what)
            ws = P.SVDWorkspace{Float64}(); P._svd_grow_dc!(ws, n)
            L = zeros(n, n); R = zeros(n, n)
            @test P._bdsdc_info!(copy(d), copy(e), L, R, ws) > 0
            @test_throws LinearAlgebra.LAPACKException P.bdsdc!(copy(d), copy(e), L, R)
        end
    end
    # the secular root finders stop on a NaN instead of iterating forever
    k = 12
    ds = collect(range(0.0, 1.0; length = k)); z = fill(1 / sqrt(k), k); z[5] = NaN
    @test isone(P._lasd4!(k, 6, ds, z, zeros(k), 1.0, zeros(k))[2])
    @test isone(P._laed4!(k, 6, ds, z, zeros(k), 1.0)[2])
end

@testitem "bdsdc: workspace check, no allocation when warm" begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    Random.seed!(2305)
    ws = P.SVDWorkspace{Float64}()
    @test_throws "grow it with _svd_grow_dc!" P._bdsdc_info!(ones(30), ones(29), zeros(30, 30), zeros(30, 30), ws)
    run!(d, e, L, R, d0) = (copyto!(d, d0); P.bdsdc!(d, e, L, R); nothing)
    @testset "n=$n" for n in (20, 64, 300)
        d0 = randn(n); e = randn(n - 1); d = similar(d0); L = zeros(n, n); R = zeros(n, n)
        run!(d, e, L, R, d0); run!(d, e, L, R, d0)
        @test iszero(@allocated run!(d, e, L, R, d0))
    end
end

@testitem "bdsdc: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra, Random
    using Base.Threads: nthreads
    const P = PureBLAS
    if nthreads() < 2
        @test_skip "needs >= 2 julia threads"
    else
        rng = Random.MersenneTwister(2306)
        try
            @testset "n=$n" for n in (300, 1200)
                d0 = randn(rng, n); e0 = randn(rng, n - 1)
                bits = Vector{UInt64}[]
                for nt in unique((1, 2, nthreads()))
                    P.set_num_threads(nt)
                    d = copy(d0); L = zeros(n, n); R = zeros(n, n)
                    P.bdsdc!(d, copy(e0), L, R)
                    push!(bits, vcat(reinterpret(UInt64, d), vec(reinterpret(UInt64, L)), vec(reinterpret(UInt64, R))))
                end
                @test all(==(bits[1]), bits)
            end
        finally
            P.set_num_threads(nthreads())
        end
    end
end

@testitem "secular equation: dlasd4 and dlaed4 roots, differences and interlacing" begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    rng = Random.MersenneTwister(2307)
    lin(a, b, k) = k == 1 ? [a] : collect(range(a, b; length = k))      # `range` refuses length 1
    poles(kind, k) = kind === :uniform ? lin(0.0, 1.0, k) :
        kind === :random ? sort!(rand(rng, k)) :
        kind === :clustered ? cumsum(vcat(0.0, Float64[isodd(i) ? 1.0e-12 : 0.2 for i in 1:(k - 1)])) :
        vcat(0.0, 10.0 .^ lin(-14.0, 0.0, k - 1))                 # graded
    @testset "k=$k, $kind, $zkind" for k in (1, 2, 3, 4, 5, 10, 40, 200),
            kind in (:uniform, :random, :clustered, :graded), zkind in (:even, :random, :tiny)
        d = poles(kind, k)
        z = zkind === :even ? ones(k) : zkind === :random ? randn(rng, k) : Float64[isodd(i) ? 1.0 : 1.0e-9 for i in 1:k]
        z ./= norm(z)
        @testset "rho=$rho" for rho in (1.0e-3, 1.0, 50.0)
            # singular value form: 1 + rho·Σ z²/(d² − σ²) = 0
            delta = zeros(k); work = zeros(k)
            for i in 1:k
                sigma, info = P._lasd4!(k, i, d, z, delta, rho, work)
                @test iszero(info)
                @test d[i] <= sigma
                i < k && @test sigma <= d[i + 1]
                i == k && @test sigma <= sqrt(d[k]^2 + rho) * (1 + 8 * eps())
                if k >= 2
                    # delta, work and sigma each accumulate the same steps with their own rounding,
                    # one per iteration (as in dlasd4), so they agree to a few ulps and not to one:
                    # the largest distance over these cases is 8.03 eps·max(d_j, sigma).
                    @test all(j -> abs(delta[j] - (d[j] - sigma)) <= 16 * eps() * max(d[j], sigma), 1:k)
                    @test all(j -> abs(work[j] - (d[j] + sigma)) <= 16 * eps() * max(d[j], sigma), 1:k)
                    terms = [z[j]^2 / (delta[j] * work[j]) for j in 1:k]
                    @test abs(1 / rho + sum(terms)) <= 64 * eps() * k * (1 / rho + sum(abs, terms))
                end
            end
            # eigenvalue form: 1 + rho·Σ z²/(d − λ) = 0
            for i in 1:k
                lam, info = P._laed4!(k, i, d, z, delta, rho)
                @test iszero(info)
                @test d[i] <= lam
                i < k && @test lam <= d[i + 1]
                i == k && @test lam <= (d[k] + rho) * (1 + 8 * eps())
                if k >= 3
                    @test all(j -> abs(delta[j] - (d[j] - lam)) <= 4 * eps() * max(abs(d[j]), abs(lam)), 1:k)
                    terms = [z[j]^2 / delta[j] for j in 1:k]
                    @test abs(1 / rho + sum(terms)) <= 64 * eps() * k * (1 / rho + sum(abs, terms))
                elseif k == 2
                    @test norm(delta) ≈ 1                       # dlaed5 returns the eigenvector
                    M = Diagonal(d) + rho * z * z'
                    @test norm(M * delta - lam * delta) <= 16 * eps() * opnorm(M)
                end
            end
        end
    end
    @test_throws DimensionMismatch P._lasd4!(4, 1, ones(3), ones(4), ones(4), 1.0, ones(4))
    @test_throws ArgumentError P._laed4!(4, 5, ones(4), ones(4), ones(4), 1.0)
end

@testitem "stedc: tridiagonal divide and conquer on clustered, graded and Wilkinson matrices" begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    rng = Random.MersenneTwister(2308)
    function tridiagonals(n)
        w = [abs((n + 1) / 2 - i) for i in 1:n]
        eg = ones(n - 1)
        for i in 21:21:(n - 1)                       # glued Wilkinson blocks
            eg[i] = 1.0e-8
        end
        g = 10.0 .^ range(0, -12; length = n)
        return (
            ("random", randn(rng, n), randn(rng, n - 1)),
            ("clustered", 1.0 .+ 1.0e-10 .* randn(rng, n), 1.0e-10 .* randn(rng, n - 1)),
            ("all equal", ones(n), ones(n - 1)),
            ("(1,2,1)", fill(2.0, n), ones(n - 1)),
            ("Wilkinson", w, ones(n - 1)),
            ("glued Wilkinson", copy(w), eg),
            ("graded", collect(g), 0.5 .* g[1:(n - 1)]),
            ("zero diagonal", zeros(n), randn(rng, n - 1)),
            ("tiny scale", 1.0e-200 .* randn(rng, n), 1.0e-200 .* randn(rng, n - 1)),
            ("huge scale", 1.0e200 .* randn(rng, n), 1.0e200 .* randn(rng, n - 1)),
        )
    end
    # Residual and orthogonality over eps·n, formed at unit scale so that no product overflows or
    # underflows, and the largest eigenvalue error against the QR-based reference.
    function check(d0, e0, d, Z)
        n = length(d0)
        nt = maximum(abs, d0) + 2 * maximum(abs, e0)
        s = iszero(nt) ? 1.0 : nt
        Ts = SymTridiagonal(d0 ./ s, e0 ./ s)
        u = eps() * n
        return norm(Ts * Z - Z * Diagonal(d ./ s)) / u, norm(Z' * Z - I) / u,
            maximum(abs, d ./ s .- eigvals(Ts)) / u
    end
    @testset "n=$n" for n in (2, 3, 24, 25, 26, 27, 50, 63, 64, 65, 100, 200, 500)
        @testset "$name" for (name, d0, e0) in tridiagonals(n)
            d = copy(d0); Z = fill(NaN, n, n)
            @test iszero(P._stedc!(d, copy(e0), Z))
            @test issorted(d)
            res, orth, verr = check(d0, e0, d, Z)
            @test res <= 20
            @test orth <= 20
            @test verr <= 20
        end
    end
    # a base case of 3 exercises the merge, and the 1- and 2-pole secular problems, at every small size
    @testset "nb=3, n=$n" for n in 4:20
        @testset "$name" for (name, d0, e0) in tridiagonals(n)
            d = copy(d0); Z = fill(NaN, n, n)
            @test iszero(P._stedc!(d, copy(e0), Z; nb = 3))
            res, orth, verr = check(d0, e0, d, Z)
            @test res <= 20
            @test orth <= 20
            @test verr <= 20
        end
    end
end

@testitem "tridiagonal eigenvectors stay orthogonal on input graded over the whole number range" begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    rng = MersenneTwister(47)
    worst = Ref(0.0)
    for t in 1:1500
        n = rand(rng, 2:40); s = rand(rng, (0.0, 1.0, 1.0e-8, 1.0e-16))
        d = s .* rand(rng, 0:1, n); e = 10.0 .^ (-300 .* rand(rng, n - 1))
        for f in (P._stedc!, (d, e, Z) -> P._steqr!('V', d, e, Z))
            Z = Matrix{Float64}(I, n, n); dd = Vector{Float64}(d)
            @test iszero(f(dd, copy(e), Z))
            worst[] = max(worst[], opnorm(Z'Z - I, 1) / (n * eps()))
            @test norm(SymTridiagonal(Vector{Float64}(d), e) * Z - Z * Diagonal(dd)) <= 50 * n * eps() * (maximum(abs, d) + maximum(e))
        end
    end
    @test worst[] <= 50
end
