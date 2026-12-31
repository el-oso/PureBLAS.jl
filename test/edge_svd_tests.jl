# Edge cases of the SVD family: gesvd!/gesvd_vals!, gebrd!/gebd2!, bdsqr!, bdsdc!, gebrd_vals!.
# References are LinearAlgebra on a Float64/ComplexF64 copy, or an identity the result must satisfy.

@testitem "edge svd: reflector of a column whose tail is zero in value but not in its partials" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    val(x) = ForwardDiff.value(x)
    val(z::Complex) = complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
    par(x, k) = ForwardDiff.partials(x, k)
    par(z::Complex, k) = complex(ForwardDiff.partials(real(z), k), ForwardDiff.partials(imag(z), k))
    @testset "N=$N" for N in (1, 3)
        D = ForwardDiff.Dual{Nothing, Float64, N}
        mk(v, s) = D(v, ForwardDiff.Partials(ntuple(k -> s * k, N)))
        # real: Hx = β·e₁ must hold in the value and in every partial
        x0 = [mk(3.0, 0.5), mk(0.0, 1.0), mk(0.0, -2.0)]
        x = copy(x0)
        β, τ = PureBLAS._larfg!(x)
        v = [one(D); x[2:end]]
        y = x0 .- τ .* v .* (transpose(v) * x0)
        @test val(τ) ≈ 2.0
        @test val(y[1]) ≈ val(β) && all(k -> par(y[1], k) ≈ par(β, k), 1:N)
        @test all(i -> abs(val(y[i])) <= 1.0e-14 && all(k -> abs(par(y[i], k)) <= 1.0e-13, 1:N), 2:3)
        @test any(i -> !iszero(par(x[i], 1)), 2:3)                # the partials reached v
        # a tail that is zero in value AND partials keeps the identity reflector
        xz = [mk(3.0, 0.5), zero(D), zero(D)]
        βz, τz = PureBLAS._larfg!(xz)
        @test iszero(val(τz)) && val(βz) == 3.0
        # complex: Hᴴx = β·e₁
        C = Complex{D}
        z0 = C[complex(mk(3.0, 0.5), mk(1.0, -0.25)), complex(mk(0.0, 1.0), mk(0.0, 0.5)), complex(mk(0.0, -2.0), mk(0.0, 1.5))]
        z = copy(z0)
        βc, τc = PureBLAS._larfg!(z)
        vc = [one(C); z[2:end]]
        yc = z0 .- conj(τc) .* vc .* (vc' * z0)
        @test abs(val(yc[1]) - val(βc)) <= 1.0e-13
        @test all(k -> abs(par(yc[1], k) - par(βc, k)) <= 1.0e-12, 1:N)
        @test all(i -> abs(val(yc[i])) <= 1.0e-13 && all(k -> abs(par(yc[i], k)) <= 1.0e-12, 1:N), 2:3)
    end
end

@testitem "edge svd: derivative of singular values at a zero-valued entry" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    # dσₖ = uₖᵀ·dA·vₖ for distinct singular values.
    function check(A0, P, N)
        D = ForwardDiff.Dual{Nothing, Float64, N}
        A = [D(A0[i, j], ForwardDiff.Partials(ntuple(k -> k * P[i, j], N))) for i in axes(A0, 1), j in axes(A0, 2)]
        (S,) = PureBLAS.gesvd!(A; want_vectors = false)
        F = svd(A0)
        ref = [dot(F.U[:, k], P * F.V[:, k]) for k in eachindex(F.S)]
        @test ForwardDiff.value.(S) ≈ F.S
        for k in 1:N
            @test [ForwardDiff.partials(s, k) for s in S] ≈ k .* ref atol = 1.0e-11
        end
        return ref
    end
    @testset "N=$N" for N in (1, 3)
        ref = check([1.0 1.0; 0.0 1.0], [0.0 0.0; 1.0 0.0], N)
        @test sort(ref) ≈ [-0.7236067977499789, 0.27639320225002106] atol = 1.0e-12
        A3 = [2.0 1.0 0.5; 0.0 3.0 1.0; 0.0 0.5 1.0]            # whole first-column tail is zero
        P3 = [0.3 -1.0 0.2; 1.0 0.4 -0.6; -2.0 0.7 0.1]
        check(A3, P3, N)
        check([2.0 1.0 0.5; 0.0 3.0 1.0; 0.0 0.5 1.0; 0.0 0.0 0.0], [P3; 1.0 -1.0 0.5], N)   # tall, zero row
        check([2.0 0.0 0.0 0.0; 1.0 3.0 0.0 0.0], [0.1 1.0 -1.0 0.5; 0.2 0.3 2.0 -0.4], N)   # wide, zero row tail
    end
end

@testitem "edge svd: subnormal and near-overflow Float64 input" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(11)
    (S,) = PureBLAS.gesvd!([1.0e-310 0.0; 0.0 1.0e-310]; want_vectors = false)
    @test S ≈ [1.0e-310, 1.0e-310] rtol = 1.0e-6
    U, S, Vt = PureBLAS.gesvd!([1.0e-310 0.0; 0.0 1.0e-310])
    @test all(isfinite, U) && all(isfinite, Vt)
    @test S ≈ [1.0e-310, 1.0e-310] rtol = 1.0e-6
    @test U' * U ≈ I
    U, S, Vt = PureBLAS.gesvd!(fill(1.0e-310, 1, 1))
    @test S ≈ [1.0e-310] rtol = 1.0e-6
    G = randn(5, 5)
    @testset "scale $s" for s in (1.0e-310, 1.0e300)
        ref = svdvals(G)
        (Sv,) = PureBLAS.gesvd!(s .* G; want_vectors = false)
        @test Sv ./ s ≈ ref rtol = 1.0e-6
        U, S, Vt = PureBLAS.gesvd!(s .* G)
        @test S ./ s ≈ ref rtol = 1.0e-6
        @test U' * U ≈ I
        @test Vt * Vt' ≈ I
        @test (U * Diagonal(S ./ s) * Vt) ≈ G rtol = 1.0e-6
    end
    # the bidiagonal solvers directly
    d0 = [1.0, 2.0, 3.0]; e0 = [1.0, 1.0]
    ref = svdvals(Matrix(Bidiagonal(d0, e0, :U)))
    d = 1.0e-310 .* d0; e = 1.0e-310 .* e0; L = zeros(3, 3); R = zeros(3, 3)
    PureBLAS.bdsdc!(d, e, L, R)
    @test d ./ 1.0e-310 ≈ ref rtol = 1.0e-6
    @test L' * L ≈ I
    @test R' * R ≈ I
    d = 1.0e-310 .* d0; e = 1.0e-310 .* e0
    PureBLAS.bdsqr!(d, e, nothing, nothing)
    @test d ./ 1.0e-310 ≈ ref rtol = 1.0e-6
end

@testitem "edge svd: ComplexF32 at scales whose squares leave the Float32 range" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(12)
    @testset "s=$s $(m)x$(n)" for s in (1.0f0, 3.0f19, 1.0f19, 1.0f-20, 1.0f-22), (m, n) in ((16, 16), (40, 24), (24, 40))
        A = s .* randn(ComplexF32, m, n)
        ref = svdvals(ComplexF64.(A))
        S = zeros(Float32, min(m, n))
        PureBLAS.gesvd_vals!(copy(A), S)
        @test all(isfinite, S)
        @test S ≈ ref rtol = 1.0e-3
        U, S2, Vt = PureBLAS.gesvd!(copy(A))
        @test all(isfinite, S2)
        @test S2 ≈ ref rtol = 1.0e-3
        @test norm(ComplexF64.(U) * Diagonal(Float64.(S2)) * ComplexF64.(Vt) - ComplexF64.(A)) <= 1.0e-3 * norm(ComplexF64.(A))
    end
end

@testitem "edge svd: generic real singular values on clustered, graded, deficient and zero input" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(13)
    Q = Matrix(qr(randn(7, 7)).Q); W = Matrix(qr(randn(7, 7)).Q)
    cases = (
        Q * Diagonal([3.0, 3.0, 3.0, 1.0, 1.0, 0.05, 0.05]) * W',       # clustered
        Q * Diagonal(10.0 .^ (0:-1:-6)) * W',                           # graded
        Q * Diagonal([2.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]) * W',         # rank 3
        zeros(7, 7),
        randn(9, 4), randn(4, 9),
    )
    @testset "$T case $c" for T in (Float32, BigFloat), c in eachindex(cases)
        A0 = cases[c]
        A = T.(A0)
        ref = svdvals(Float64.(A))
        (S,) = PureBLAS.gesvd!(copy(A); want_vectors = false)
        @test S isa Vector{T}
        @test issorted(S; rev = true) && all(>=(0), S)
        tol = (T === Float32 ? 1.0e-5 : 1.0e-12) * max(ref[1], 1.0)
        @test maximum(abs.(Float64.(S) .- ref)) <= tol
    end
    # graded bidiagonal: every singular value to high RELATIVE accuracy, both sweep directions
    @testset "bdsqr! graded $T rev=$rv" for T in (Float32, Float64, BigFloat), rv in (false, true)
        d0 = 10.0 .^ (0:-2:-12); rv && reverse!(d0)
        e0 = [sqrt(d0[i] * d0[i + 1]) / 4 for i in 1:6]
        d = T.(d0); e = T.(e0)
        ref = svdvals(Bidiagonal(d0, e0, :U))                       # LAPACK's relatively accurate solver
        PureBLAS.bdsqr!(d, e, nothing, nothing)
        @test all(i -> abs(d[i] - ref[i]) <= (T === Float32 ? 1.0e-4 : 1.0e-9) * ref[i], eachindex(d))
    end
end

@testitem "edge svd: real bdsqr! accumulates U and V, and reports non-convergence" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(14)
    @testset "$T n=$n" for T in (Float32, Float64, BigFloat), n in (1, 2, 6, 15)
        d0 = T.(randn(n)); e0 = T.(randn(n - 1))
        B = Matrix(Bidiagonal(d0, e0, :U))
        d = copy(d0); e = copy(e0)
        U = Matrix{T}(I, n, n); V = Matrix{T}(I, n, n)
        @test PureBLAS.bdsqr!(d, e, U, V) === d
        tol = 200 * eps(T) * (norm(B) + 1)
        @test norm(U * Diagonal(d) * V' - B) <= tol
        @test norm(U' * U - I) <= 200 * eps(T)
        @test norm(V' * V - I) <= 200 * eps(T)
        @test issorted(d; rev = true) && all(>=(0), d)
    end
    # a superdiagonal that is exactly zero, and an all-zero bidiagonal
    d = [3.0, 0.0, 2.0, 1.0]; e = [1.0, 0.0, 0.5]
    ref = svdvals(Matrix(Bidiagonal(copy(d), copy(e), :U)))
    @test PureBLAS.bdsqr!(d, e, nothing, nothing) ≈ ref
    @test PureBLAS.bdsqr!(zeros(4), zeros(3), nothing, nothing) == zeros(4)
    @test isempty(PureBLAS.bdsqr!(Float64[], Float64[], nothing, nothing))
    @test iszero(PureBLAS._bdsqr_info!([2.0, 1.0], [0.5], nothing, nothing))
    # NaN never converges: the failure is an exception carrying LAPACK's info, not a silent return
    @test_throws LAPACKException PureBLAS.bdsqr!([NaN, 1.0, 2.0], [1.0, 1.0], nothing, nothing)
    @test PureBLAS._bdsqr_info!([NaN, 1.0, 2.0], [1.0, 1.0], nothing, nothing) > 0
    # sizes
    @test_throws DimensionMismatch PureBLAS.bdsqr!(ones(4), ones(2), nothing, nothing)
    @test_throws DimensionMismatch PureBLAS.bdsqr!(ones(4), ones(3), zeros(4, 3), nothing)
    @test_throws DimensionMismatch PureBLAS.bdsqr!(ones(4), ones(3), nothing, zeros(4, 3))
end

@testitem "edge svd: complex bdsqr! for both uplo, absent operands, and argument checks" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(15)
    n = 6
    @testset "uplo=$uplo" for uplo in ('U', 'L')
        d0 = randn(n); e0 = randn(n - 1)
        B = Matrix(Bidiagonal(d0, e0, uplo == 'U' ? :U : :L))
        d = copy(d0); e = copy(e0)
        Vt = Matrix{ComplexF64}(I, n, n); U = Matrix{ComplexF64}(I, n, n); C = Matrix{ComplexF64}(I, n, n)
        PureBLAS.bdsqr!(uplo, d, e, Vt, U, C)
        @test norm(U * Diagonal(d) * Vt - B) <= 1.0e-12 * (norm(B) + 1)
        @test norm(C - U') <= 1.0e-12                                  # C = Uᴴ·I
        @test issorted(d; rev = true) && all(>=(0), d)
        # absent operands: the free dimension is zero
        d = copy(d0); e = copy(e0)
        PureBLAS.bdsqr!(uplo, d, e, zeros(ComplexF64, n, 0), zeros(ComplexF64, 0, n), zeros(ComplexF64, n, 0))
        @test d ≈ svdvals(B)
    end
    z(r, c) = zeros(ComplexF64, r, c)
    @test_throws ArgumentError PureBLAS.bdsqr!('X', ones(n), ones(n - 1), z(n, 0), z(0, n), z(n, 0))
    @test_throws DimensionMismatch PureBLAS.bdsqr!('U', ones(n), ones(n - 2), z(n, 0), z(0, n), z(n, 0))
    @test_throws DimensionMismatch PureBLAS.bdsqr!('U', ones(n), ones(n - 1), z(0, 3), z(0, n), z(n, 0))   # 0×k Vt
    @test_throws DimensionMismatch PureBLAS.bdsqr!('U', ones(n), ones(n - 1), z(n, 0), z(3, 0), z(n, 0))   # k×0 U
    @test_throws DimensionMismatch PureBLAS.bdsqr!('U', ones(n), ones(n - 1), z(n, 0), z(0, n), z(0, 3))   # 0×k C
    @test_throws DimensionMismatch PureBLAS.bdsqr!('U', ones(n), ones(n - 1), z(n - 1, 2), z(0, n), z(n, 0))
end

@testitem "edge svd: bdsdc! sizes, empty input and results" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(16)
    @test isempty(PureBLAS.bdsdc!(Float64[], Float64[], zeros(0, 0), zeros(0, 0)))
    @test_throws DimensionMismatch PureBLAS.bdsdc!(ones(4), ones(2), zeros(4, 4), zeros(4, 4))
    @test_throws DimensionMismatch PureBLAS.bdsdc!(ones(4), ones(3), zeros(3, 4), zeros(4, 4))
    @test_throws DimensionMismatch PureBLAS.bdsdc!(ones(4), ones(3), zeros(4, 4), zeros(4, 5))
    @testset "n=$n" for n in (1, 2, 7, 70, 150)                       # 70, 150: past the divide cut
        d0 = randn(n); e0 = randn(n - 1)
        n >= 7 && (d0[3] = 0.0; e0[5] = 0.0)
        B = Matrix(Bidiagonal(d0, e0, :U))
        d = copy(d0); e = copy(e0); L = zeros(n, n); R = zeros(n, n)
        @test PureBLAS.bdsdc!(d, e, L, R) === d
        @test e == e0                                                  # e is not written
        @test issorted(d; rev = true) && all(>=(0), d)
        @test d ≈ svdvals(B) atol = 1.0e-12 * (norm(B) + 1)
        @test norm(L * Diagonal(d) * R' - B) <= 1.0e-11 * (norm(B) + 1)
        @test norm(L' * L - I) <= 1.0e-11
        @test norm(R' * R - I) <= 1.0e-11
    end
end

@testitem "edge svd: Float64 and complex drivers on clustered, graded, deficient and zero matrices" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(17)
    function spectra(n)
        return (
            vcat(fill(3.0, n ÷ 3), fill(1.0, n ÷ 3), fill(0.05, n - 2 * (n ÷ 3))),    # clustered
            10.0 .^ range(0, -12; length = n),                                         # graded
            vcat(collect(range(2.0, 1.0; length = n ÷ 2)), zeros(n - n ÷ 2)),          # rank n÷2
            zeros(n),
            ones(n),                                                                    # one cluster
        )
    end
    @testset "$T n=$n case $c" for T in (Float64, ComplexF64), n in (5, 80), c in 1:5
        s = spectra(n)[c]
        Q = Matrix(qr(randn(T, n + 3, n)).Q)[:, 1:n]; W = Matrix(qr(randn(T, n, n)).Q)
        A = Q * Diagonal(s) * W'
        ref = sort(s; rev = true)
        S = zeros(n)
        PureBLAS.gesvd_vals!(copy(A), S)
        @test maximum(abs.(S .- ref)) <= 1.0e-12 * max(ref[1], 1.0)
        U, S2, Vt = PureBLAS.gesvd!(copy(A))
        @test maximum(abs.(S2 .- ref)) <= 1.0e-12 * max(ref[1], 1.0)
        @test norm(U * Diagonal(S2) * Vt - A) <= 1.0e-11 * max(ref[1], 1.0)
        @test norm(U' * U - I) <= 1.0e-11
        @test norm(Vt * Vt' - I) <= 1.0e-11
    end
end

@testitem "edge svd: full_u and full_v factors" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(18)
    @testset "$T" for T in (Float64, ComplexF64)
        A = randn(T, 7, 4)
        U = zeros(T, 7, 7); S = zeros(4); Vt = zeros(T, 4, 4)
        PureBLAS.gesvd!(copy(A), U, S, Vt; full_u = true)
        @test S ≈ svdvals(A)
        @test norm(U' * U - I) <= 1.0e-12
        @test norm(U[:, 1:4] * Diagonal(S) * Vt - A) <= 1.0e-12 * norm(A)
        A = randn(T, 4, 7)
        U = zeros(T, 4, 4); S = zeros(4); Vt = zeros(T, 7, 7)
        PureBLAS.gesvd!(copy(A), U, S, Vt; full_v = true)
        @test S ≈ svdvals(A)
        @test norm(Vt * Vt' - I) <= 1.0e-12
        @test norm(U * Diagonal(S) * Vt[1:4, :] - A) <= 1.0e-12 * norm(A)
        # economy factors of a wide matrix
        U = zeros(T, 4, 4); S = zeros(4); Vt = zeros(T, 4, 7)
        PureBLAS.gesvd!(copy(A), U, S, Vt)
        @test norm(U * Diagonal(S) * Vt - A) <= 1.0e-12 * norm(A)
    end
end

@testitem "edge svd: empty and one-dimensional shapes" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(19)
    @testset "$T $(m)x$(n)" for T in (Float64, ComplexF64), (m, n) in ((0, 3), (3, 0), (0, 0))
        U, S, Vt = PureBLAS.gesvd!(zeros(T, m, n))
        @test size(U) == (m, 0) && isempty(S) && size(Vt) == (0, n)
        @test isempty(PureBLAS.gesvd!(zeros(T, m, n); want_vectors = false)[1])
    end
    @testset "generic $T $(m)x$(n)" for T in (Float32, BigFloat), (m, n) in ((0, 3), (3, 0))
        @test isempty(PureBLAS.gesvd!(zeros(T, m, n); want_vectors = false)[1])
    end
    # a full factor of an empty matrix is the identity
    U = fill(NaN, 3, 3); Vt = zeros(0, 0)
    PureBLAS.gesvd!(zeros(3, 0), U, Float64[], Vt; full_u = true)
    @test U == Matrix(I, 3, 3)
    Vt = fill(NaN, 3, 3)
    PureBLAS.gesvd!(zeros(0, 3), zeros(0, 0), Float64[], Vt; full_v = true)
    @test Vt == Matrix(I, 3, 3)
    @testset "$T $(m)x$(n)" for T in (Float64, ComplexF64), (m, n) in ((1, 5), (5, 1), (1, 1))
        A = randn(T, m, n)
        U, S, Vt = PureBLAS.gesvd!(copy(A))
        @test S ≈ svdvals(A)
        @test U * Diagonal(S) * Vt ≈ A
        @test PureBLAS.gesvd!(copy(A); want_vectors = false)[1] ≈ svdvals(A)
    end
    @testset "generic $T $(m)x$(n)" for T in (Float32, BigFloat), (m, n) in ((1, 5), (5, 1), (1, 1))
        A = T.(randn(m, n))
        @test Float64.(PureBLAS.gesvd!(copy(A); want_vectors = false)[1]) ≈ svdvals(Float64.(A)) rtol = 1.0e-5
    end
end

@testitem "edge svd: undersized outputs throw before anything is written" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(20)
    @testset "$T" for T in (Float64, ComplexF64)
        A0 = randn(T, 5, 3); A = copy(A0)
        z(r, c) = zeros(T, r, c)
        @test_throws DimensionMismatch PureBLAS.gesvd!(A, z(5, 2), zeros(3), z(3, 3))
        @test_throws DimensionMismatch PureBLAS.gesvd!(A, z(4, 3), zeros(3), z(3, 3))
        @test_throws DimensionMismatch PureBLAS.gesvd!(A, z(5, 3), zeros(2), z(3, 3))
        @test_throws DimensionMismatch PureBLAS.gesvd!(A, z(5, 3), zeros(3), z(2, 3))
        @test_throws DimensionMismatch PureBLAS.gesvd!(A, z(5, 3), zeros(3), z(3, 2))
        @test_throws DimensionMismatch PureBLAS.gesvd!(A, z(5, 3), zeros(3), z(3, 3); full_u = true)
        @test_throws "S must have length at least 3" PureBLAS.gesvd_vals!(A, zeros(2))
        B0 = randn(T, 3, 5); B = copy(B0)
        @test_throws DimensionMismatch PureBLAS.gesvd!(B, z(3, 3), zeros(3), z(3, 5); full_v = true)
        @test_throws DimensionMismatch PureBLAS.gesvd!(B, z(3, 2), zeros(3), z(3, 5))
        @test_throws DimensionMismatch PureBLAS.gesvd_vals!(B, zeros(2))
        @test A == A0 && B == B0
        # the reduction
        tq = zeros(T, 3); tp = zeros(T, 3)
        for f! in (PureBLAS.gebrd!, PureBLAS.gebd2!)
            @test_throws DimensionMismatch f!(A, zeros(2), zeros(2), tq, tp)
            @test_throws DimensionMismatch f!(A, zeros(3), zeros(1), tq, tp)
            @test_throws DimensionMismatch f!(A, zeros(3), zeros(2), zeros(T, 2), tp)
            @test_throws DimensionMismatch f!(A, zeros(3), zeros(2), tq, zeros(T, 2))
            @test_throws ArgumentError f!(B, zeros(3), zeros(2), tq, tp)                # m < n
        end
        @test A == A0 && B == B0
    end
    @testset "generic $T" for T in (Float32, BigFloat)
        A0 = T.(randn(5, 3)); A = copy(A0)
        @test_throws DimensionMismatch PureBLAS.gesvd_vals!(A, zeros(T, 2))
        @test A == A0
        S = fill(T(-1), 5)                                         # longer than needed: the rest is untouched
        PureBLAS.gesvd_vals!(A, S)
        @test Float64.(S[1:3]) ≈ svdvals(Float64.(A0)) rtol = 1.0e-5
        @test all(==(T(-1)), S[4:5])
    end
    @test_throws DimensionMismatch PureBLAS.gebrd_vals!(randn(6, 4), zeros(3), zeros(3))
    @test_throws DimensionMismatch PureBLAS.gebrd_vals!(randn(6, 4), zeros(4), zeros(2))
end

@testitem "edge svd: gebrd! at panel widths other than the default" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(21)
    @testset "$T nb=$nb" for T in (Float64, ComplexF64), nb in (1, 2, 4, 16, 32, 64)
        A0 = randn(T, 90, 70); A = copy(A0)
        d = zeros(70); e = zeros(69); tq = zeros(T, 70); tp = zeros(T, 70)
        PureBLAS.gebrd!(A, d, e, tq, tp; nb)
        @test svdvals(Bidiagonal(d, e, :U)) ≈ svdvals(A0)
    end
    # the workspace-taking method checks its panels instead of indexing past them
    A = randn(40, 30); d = zeros(30); e = zeros(29); tq = zeros(30); tp = zeros(30)
    @test_throws ArgumentError PureBLAS.gebrd!(A, d, e, tq, tp, PureBLAS.SVDWorkspace{Float64}(); nb = 8)
    Ac = randn(ComplexF64, 40, 30); tqc = zeros(ComplexF64, 30); tpc = zeros(ComplexF64, 30)
    @test_throws ArgumentError PureBLAS.gebrd!(Ac, d, e, tqc, tpc, PureBLAS.SVDWorkspace{ComplexF64}(); nb = 8)
end

@testitem "edge svd: gebrd_vals! (two-stage reduction) preserves the singular values" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(22)
    @testset "$(m)x$(n) b=$b" for (m, n) in ((50, 30), (64, 64), (9, 1), (3, 2)), b in (0, 1, 4, 16)
        A0 = randn(m, n); A = copy(A0)
        d = zeros(n); e = zeros(max(n - 1, 0))
        if iszero(b)
            PureBLAS.gebrd_vals!(A, d, e)
        else
            PureBLAS.gebrd_vals!(A, d, e; b)
        end
        @test svdvals(Bidiagonal(d, e, :U)) ≈ svdvals(A0)
    end
    @test_throws ArgumentError PureBLAS.gebrd_vals!(randn(6, 4), zeros(4), zeros(3); b = 0)
end

@testitem "edge svd: views with a row step, and memory outside the outputs" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(23)
    @testset "$T" for T in (Float64, ComplexF64, Float32)
        P0 = T.(randn(ComplexF64 <: T ? ComplexF64 : Float64, 12, 6)); P = copy(P0)
        A = view(P, 1:2:9, 2:4)                                    # 5×3, row step 2
        ref = svdvals(ComplexF64.(Matrix(A)))
        Sbuf = fill(real(T)(-7), 5); S = view(Sbuf, 2:4)
        PureBLAS.gesvd_vals!(A, S)
        @test Float64.(S) ≈ ref rtol = 1.0e-5
        @test Sbuf[1] == -7 && Sbuf[5] == -7
        mask = trues(12, 6); mask[1:2:9, 2:4] .= false
        @test P[mask] == P0[mask]
    end
    @testset "vectors $T" for T in (Float64, ComplexF64)
        P0 = randn(T, 12, 6); P = copy(P0)
        A = view(P, 1:2:9, 2:4); A0 = Matrix(A)
        Ub = fill(T(7), 12, 5); Sb = fill(7.0, 6); Vb = fill(T(7), 5, 8)
        U = view(Ub, 2:2:10, 2:4); S = view(Sb, 3:5); Vt = view(Vb, 2:4, 1:2:5)
        PureBLAS.gesvd!(A, U, S, Vt)
        @test S ≈ svdvals(A0)
        @test norm(Matrix(U) * Diagonal(Vector(S)) * Matrix(Vt) - A0) <= 1.0e-12 * norm(A0)
        um = trues(12, 5); um[2:2:10, 2:4] .= false
        vm = trues(5, 8); vm[2:4, 1:2:5] .= false
        @test all(==(7), Ub[um]) && all(==(7), Vb[vm]) && all(==(7), Sb[[1, 2, 6]])
        mask = trues(12, 6); mask[1:2:9, 2:4] .= false
        @test P[mask] == P0[mask]
    end
end

@testitem "edge svd: NaN input is not returned as a finite answer" begin
    using PureBLAS, LinearAlgebra
    @testset "$T n=$n" for T in (Float64, ComplexF64), n in (4,)
        A = Matrix{T}(I, n, n); A[2, 3] = NaN
        r = try
            PureBLAS.gesvd!(copy(A))
        catch err
            err
        end
        @test r isa LAPACKException || any(isnan, r[2])
        v = try
            PureBLAS.gesvd!(copy(A); want_vectors = false)
        catch err
            err
        end
        @test v isa LAPACKException || any(isnan, v[1])
    end
end

@testitem "edge svd: in-place entries do not allocate at steady state" begin
    using PureBLAS, LinearAlgebra, ForwardDiff, Random
    Random.seed!(24)
    function vals_bytes(A, A0, S)
        copyto!(A, A0); PureBLAS.gesvd_vals!(A, S)
        copyto!(A, A0)
        return @allocated PureBLAS.gesvd_vals!(A, S)
    end
    function full_bytes(A, A0, U, S, Vt)
        copyto!(A, A0); PureBLAS.gesvd!(A, U, S, Vt)
        copyto!(A, A0)
        return @allocated PureBLAS.gesvd!(A, U, S, Vt)
    end
    D = ForwardDiff.Dual{Nothing, Float64, 2}
    @testset "values $T $(m)x$(n)" for T in (Float64, ComplexF64, ComplexF32, Float32, D), (m, n) in ((9, 6), (6, 9))
        A0 = T <: ForwardDiff.Dual ?
            [D(randn(), ForwardDiff.Partials((randn(), randn()))) for _ in 1:m, _ in 1:n] : randn(T, m, n)
        A = copy(A0); S = zeros(real(T), 6)
        vals_bytes(A, A0, S)
        @test iszero(vals_bytes(A, A0, S))
    end
    @testset "vectors $T $(m)x$(n)" for T in (Float64, ComplexF64, ComplexF32), (m, n) in ((9, 6), (6, 9))
        A0 = randn(T, m, n); A = copy(A0)
        U = zeros(T, m, 6); S = zeros(real(T), 6); Vt = zeros(T, 6, n)
        full_bytes(A, A0, U, S, Vt)
        @test iszero(full_bytes(A, A0, U, S, Vt))
    end
    # shapes that alternate reuse the workspace once the largest of each dimension has been seen
    # (one shape has more rows, the other more columns)
    function alternate_bytes(A1, B1, U1, V1, A2, B2, U2, V2, S)
        copyto!(A1, B1); PureBLAS.gesvd!(A1, U1, S, V1)
        copyto!(A2, B2); PureBLAS.gesvd!(A2, U2, S, V2)
        copyto!(A1, B1); copyto!(A2, B2)
        return @allocated (PureBLAS.gesvd!(A1, U1, S, V1); PureBLAS.gesvd!(A2, U2, S, V2))
    end
    B1 = randn(40, 12); B2 = randn(30, 20); S = zeros(20)
    A1 = copy(B1); A2 = copy(B2)
    U1 = zeros(40, 12); V1 = zeros(12, 12); U2 = zeros(30, 20); V2 = zeros(20, 20)
    alternate_bytes(A1, B1, U1, V1, A2, B2, U2, V2, S)
    @test iszero(alternate_bytes(A1, B1, U1, V1, A2, B2, U2, V2, S))
end

@testitem "edge svd: a column zero in value with live partials is an error, not a silent identity" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    @testset "N=$N" for N in (1, 3)
        D = ForwardDiff.Dual{Nothing, Float64, N}
        mk(v, s) = D(v, ForwardDiff.Partials(ntuple(k -> s * k, N)))
        A = [mk(0.0, 1.0 + i + 2j) for i in 1:3, j in 1:3]                 # zero matrix, live partials
        @test_throws "has no derivative" PureBLAS.gesvd!(copy(A); want_vectors = false)
        @test_throws "has no derivative" PureBLAS.geqrf!(copy(A), zeros(D, 3))
        A2 = [mk(i == 1 && j == 1 ? 2.0 : 0.0, 1.0 + i + 2j) for i in 1:3, j in 1:3]   # rank 1 in value
        @test_throws ArgumentError PureBLAS.gesvd!(copy(A2); want_vectors = false)
        @test_throws ArgumentError PureBLAS.geqrf!(copy(A2), zeros(D, 3))
        C = Complex{D}
        Ac = [complex(mk(0.0, 1.0 + i), mk(0.0, 0.5 * j)) for i in 1:3, j in 1:2]
        @test_throws "has no derivative" PureBLAS.gebd2!(Ac, zeros(D, 2), zeros(D, 1), zeros(C, 2), zeros(C, 2))
        # zero in value AND in the partials is the identity reflector, as for plain numbers
        (S,) = PureBLAS.gesvd!(zeros(D, 3, 3); want_vectors = false)
        @test all(iszero, S)
        Q = [mk(1.0 + i * i + j, 1.0) for i in 1:3, j in 1:3]; Q[:, 1] .= zero(D)
        tau = zeros(D, 3)
        PureBLAS.geqrf!(Q, tau)
        @test isinf(ForwardDiff.value(tau[1])) && all(iszero, Q[:, 1])
    end
end

@testitem "edge svd: gelsd reports an SVD that does not converge" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(25)
    @testset "$T" for T in (Float64, Float32, ComplexF64)
        G = randn(T, 5, 4)
        rk, info = PureBLAS._gelsd_info!(copy(G), randn(T, 5, 1), -1.0, zeros(real(T), 4))
        @test rk == 4 && iszero(info)
        A = Matrix{T}(I, 5, 4); A[2, 3] = NaN
        rk, info = PureBLAS._gelsd_info!(copy(A), ones(T, 5, 1), -1.0, zeros(real(T), 4))
        @test info > 0
        @test_throws LAPACKException PureBLAS.gelsd!(copy(A), ones(T, 5, 1), -1.0)
    end
    # the C entries store that info
    function cinfo(::Type{T}, A0) where {T}
        A = copy(A0); B = ones(T, 5, 1); S = zeros(real(T), 4); work = zeros(T, 8); rwork = zeros(real(T), 8)
        m = Int64[5]; n = Int64[4]; nrhs = Int64[1]; ld = Int64[5]; rcond = real(T)[-1]
        rank = Int64[-1]; lwork = Int64[8]; iwork = zeros(Int64, 8); info = Int64[-99]
        GC.@preserve A B S work rwork m n nrhs ld rcond rank lwork iwork info begin
            if T <: Complex
                PureBLAS.zgelsd_64_(
                    pointer(m), pointer(n), pointer(nrhs), pointer(A), pointer(ld), pointer(B), pointer(ld),
                    pointer(S), pointer(rcond), pointer(rank), pointer(work), pointer(lwork), pointer(rwork),
                    pointer(iwork), pointer(info)
                )
            else
                PureBLAS.dgelsd_64_(
                    pointer(m), pointer(n), pointer(nrhs), pointer(A), pointer(ld), pointer(B), pointer(ld),
                    pointer(S), pointer(rcond), pointer(rank), pointer(work), pointer(lwork),
                    pointer(iwork), pointer(info)
                )
            end
        end
        return info[1], rank[1]
    end
    @testset "C entry $T" for T in (Float64, ComplexF64)
        @test cinfo(T, randn(T, 5, 4)) == (0, 4)
        A = Matrix{T}(I, 5, 4); A[2, 3] = NaN
        @test cinfo(T, A)[1] > 0
    end
end

@testitem "edge svd: the one-sweep unblocked reduction agrees with gebd2!" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(23)
    fused(A0::Matrix{T}) where {T} = begin
        m, n = size(A0); A = copy(A0); R = real(T)
        d = zeros(R, n); e = zeros(R, max(n - 1, 0)); tq = zeros(T, n); tp = zeros(T, n)
        PureBLAS._gebd2_fused!(A, d, e, tq, tp, zeros(T, n), zeros(T, n), zeros(T, m), zeros(T, m))
        (A, d, e, tq, tp)
    end
    @testset "$T $m×$n scale $sc" for T in (Float64, ComplexF64, ComplexF32),
            (m, n) in ((1, 1), (2, 2), (7, 7), (40, 40), (53, 31), (9, 1)), sc in (1.0, 1.0e-160, 1.0e160)
        (T == ComplexF32 && sc != 1.0) && continue
        A0 = randn(T, m, n) .* real(T)(sc); R = real(T)
        if m == 40                       # an identity column reflector and an identity row reflector
            A0[2:end, 1] .= 0; A0[1, 3:end] .= 0
        end
        A = copy(A0); d = zeros(R, n); e = zeros(R, max(n - 1, 0)); tq = zeros(T, n); tp = zeros(T, n)
        PureBLAS.gebd2!(A, d, e, tq, tp)
        tol = sqrt(eps(R)) / 100
        for (r, f) in zip((A, d, e, tq, tp), fused(A0))
            @test isapprox(r, f; rtol = tol, atol = tol * R(sc))
        end
        # A complex pivot needs a nonzero τ to become real even with a zero tail.
        m == 40 && T <: Real && @test iszero(tq[1]) && iszero(tp[1])
    end
    # Float32 has no gebd2! method; the bidiagonal must carry the singular values.
    A0 = randn(Float32, 30, 20); _, d, e, _, _ = fused(A0)
    @test svdvals(Bidiagonal(d, e, :U)) ≈ svdvals(A0)
    # NaN input reaches the output
    A0 = randn(12, 12); A0[5, 7] = NaN
    @test any(isnan, fused(A0)[2])
    # the drivers reach it below the residency bound, and do not allocate there
    @testset "driver $T" for T in (Float64, ComplexF64)
        n = 40
        # the complex form runs only where a vector holds four numbers
        @test PureBLAS._brd_unb(n, n, T) == (T === Float64 || PureBLAS._vwidth(Float64) >= 8)
        A0 = randn(T, n, n); A = copy(A0)
        d = zeros(n); e = zeros(n - 1); tq = zeros(T, n); tp = zeros(T, n)
        brd!(A, d, e, tq, tp) = (PureBLAS.gebrd!(A, d, e, tq, tp); nothing)
        brd!(A, d, e, tq, tp)
        @test svdvals(Bidiagonal(d, e, :U)) ≈ svdvals(A0)
        @test isapprox(A, fused(A0)[1]; rtol = 1.0e-10)
        copyto!(A, A0)
        @test (@allocated brd!(A, d, e, tq, tp)) == 0
    end
end

# The five-argument `gebrd!` admits every `T <: Number`. Element types with no blocked kernel (Float32,
# dual numbers) take the unblocked reduction. The bidiagonal must carry A's singular values and, as
# after `gebd2!`, sit on A's diagonal and superdiagonal.
@testitem "edge svd: gebrd! without a workspace, every admitted element type" begin
    using PureBLAS, LinearAlgebra, ForwardDiff, Random
    Random.seed!(31)
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    val(x) = x isa ForwardDiff.Dual ? ForwardDiff.value(x) : x
    @testset "$T" for T in (Float32, Float64, ComplexF32, ComplexF64, D1)
        m, n = 20, 12
        A0 = T <: ForwardDiff.Dual ? T.(randn(m, n), ForwardDiff.Partials.(tuple.(randn(m, n)))) : randn(T, m, n)
        A = copy(A0)
        R = T <: ForwardDiff.Dual ? T : real(T)
        d = zeros(R, n); e = zeros(R, n - 1); tauq = zeros(T, n); taup = zeros(T, n)
        @test PureBLAS.gebrd!(A, d, e, tauq, taup) === A
        ref = svdvals(val.(A0))
        got = svdvals(Bidiagonal(Float64.(val.(d)), Float64.(val.(e)), :U))
        @test maximum(abs, got .- ref) / ref[1] < (T in (Float32, ComplexF32) ? 1.0e-5 : 1.0e-12)
        @test all(i -> A[i, i] == d[i], 1:n) && all(i -> A[i, i + 1] == e[i], 1:(n - 1))
    end
    z5 = zeros(Float32, 5)
    @test_throws ArgumentError PureBLAS.gebrd!(randn(Float32, 3, 5), z5, zeros(Float32, 4), z5, z5)
    @test_throws DimensionMismatch PureBLAS.gebrd!(randn(Float32, 5, 3), zeros(Float32, 2), zeros(Float32, 2), z5, z5)
end

@testitem "edge svd: derivatives of singular values where the bidiagonal splits" begin
    using PureBLAS, LinearAlgebra, Random, ForwardDiff
    rng = MersenneTwister(43)
    for A0 in (
                Matrix(Diagonal([3.0, 2.0, 1.0])), Matrix(Diagonal([5.0, 4.0, 3.0, 2.0, 1.0])),
                [2.0 1 0 0; 1 5 0 0; 0 0 3 1; 0 0 1 9], [Matrix(Diagonal([3.0, 2.0, 1.0])); zeros(2, 3)],
            ), N in (1, 3)
        E = [randn(rng, size(A0)...) for _ in 1:N]
        A = [ForwardDiff.Dual{Nothing}(A0[i, j], ntuple(k -> E[k][i, j], N)) for i in axes(A0, 1), j in axes(A0, 2)]
        (S,) = PureBLAS.gesvd!(A; want_vectors = false)
        F = svd(A0)
        for i in eachindex(F.S), k in 1:N
            @test ForwardDiff.value(S[i]) ≈ F.S[i] rtol = 1.0e-13
            @test ForwardDiff.partials(S[i], k) ≈ dot(F.U[:, i], E[k] * F.V[:, i]) atol = 1.0e-12
        end
    end
    # A repeated value has no derivative of its own once partials were dropped.
    A = ForwardDiff.Dual{Nothing}.(Matrix(2.0I, 3, 3), randn(rng, 3, 3))
    @test_throws "has no derivative" PureBLAS.gesvd!(A; want_vectors = false)
end
