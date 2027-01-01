# Edge cases of BLAS level 2: diagonals whose reciprocal is not a normal number, zero coefficients next
# to non-finite data, dual numbers with a zero value and live partials, empty shapes, views, and the
# real 'C' forms of the banded routines. Every reference is written out here or taken from
# LinearAlgebra.

@testmodule EdgeL2 begin
    using ForwardDiff
    using ForwardDiff: Dual, value, partials
    export naive_mv, naive_mtv, flat, dz, dmk, packU, bits

    # y[i] = Σ_j A[i,j]·x[j] and y[j] = Σ_i A[i,j]·x[i], no shortcut of any kind.
    naive_mv(A, x) = [sum(A[i, j] * x[j] for j in axes(A, 2)) for i in axes(A, 1)]
    naive_mtv(A, x) = [sum(A[i, j] * x[i] for i in axes(A, 1)) for j in axes(A, 2)]
    # Value and every partial of each element, as one Float64 vector.
    flat(X) = [Float64(c) for d in X for c in (value(d), partials(d)...)]
    # A dual with value zero and N nonzero partials.
    dz(::Type{V}, N::Int) where {V} = Dual{Nothing}(zero(V), ntuple(i -> V(i) / 2 + 1, N))
    # A random array of duals with N partials.
    dmk(::Type{V}, N::Int, dims::Int...) where {V} =
        map(_ -> Dual{Nothing}(randn(V), ntuple(_ -> randn(V), N)), CartesianIndices(dims))
    # Upper-packed storage of the upper triangle of S.
    packU(S) = [S[i, j] for j in axes(S, 2) for i in 1:j]
    # The bytes of an isbits vector, for comparisons that must see -0.0 and NaN payloads.
    bits(v::Vector) = collect(reinterpret(UInt8, v))
end

@testitem "edge L2: real trsv divides where a diagonal reciprocal is not a normal number" begin
    using PureBLAS, LinearAlgebra
    @testset "$T n=$n $ul$tr $mode" for T in (Float32, Float64), n in (1, 7, 8, 16, 17, 40, 70, 600),
            ul in ('U', 'L'), tr in ('N', 'T', 'C'), mode in (:all, :first, :last)

        sub = nextfloat(zero(T), 4)                    # subnormal, and inv(sub) is Inf
        d = fill(T(2), n)
        mode === :all ? fill!(d, sub) : mode === :first ? (d[1] = sub) : (d[n] = sub)
        want = T.(1:n)
        b = d .* want                                  # exact: small integer multiples
        # A and x are views with guard elements around them.
        buf = fill(T(-7), n + 3, n + 2); A = view(buf, 2:(n + 1), 2:(n + 1)); fill!(A, zero(T))
        for i in 1:n
            A[i, i] = d[i]
        end
        xb = fill(T(-9), n + 4); x = view(xb, 3:(n + 2)); x .= b
        PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')
        @test x == want
        @test count(==(T(-7)), buf) == length(buf) - n * n
        @test xb[1:2] == fill(T(-9), 2) && xb[(n + 3):(n + 4)] == fill(T(-9), 2)
        # A row step of 2 in x takes the generic loop, which divides.
        xs = view(zeros(T, 2n), 1:2:(2n)); xs .= b
        PureBLAS.trsv!(A, xs; uplo = ul, trans = tr, diag = 'N')
        @test xs == want
        # A unit diagonal is not read.
        x .= want
        PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'U')
        @test x == want
    end
    # Small integers times a power of two, so every step is exact and a wrong solve direction or a
    # swapped index changes the answer. `s` scales the rows of op(A), so the solution stays `want`.
    @testset "dense $T n=$n $ul$tr $mode" for T in (Float32, Float64), n in (2, 7, 8, 16, 17, 40, 70, 130),
            ul in ('U', 'L'), tr in ('N', 'T'), mode in (:all, :first, :mid, :last)

        tiny = ldexp(one(T), exponent(floatmin(T)) - 10)
        s = mode === :all ? fill(tiny, n) : ones(T, n)
        mode === :first && (s[1] = tiny)
        mode === :mid && (s[cld(n, 2)] = tiny)        # a panel between panels the register solve accepts
        mode === :last && (s[n] = tiny)
        M = T[i == j ? 1 + i % 2 : (3i + 5j) % 7 - 3 for i in 1:n, j in 1:n]
        ul == 'U' ? triu!(M) : tril!(M)
        want = T.(1:n)
        b = s .* (tr == 'N' ? M * want : transpose(M) * want)
        A = tr == 'N' ? s .* M : M .* transpose(s)
        x = copy(b)
        PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')
        @test x == want
    end
    # The special entry is the last one solved, so it cannot spread to the other elements.
    @testset "diagonal $d, $T n=$n $ul$tr" for T in (Float32, Float64), d in (NaN, Inf, -Inf, 0.0, -0.0),
            n in (1, 8, 17, 70), ul in ('U', 'L'), tr in ('N', 'T')

        A = T[i == j ? 2 : (3i + 5j) % 7 - 3 for i in 1:n, j in 1:n]
        ul == 'U' ? triu!(A) : tril!(A)
        want = T.(1:n)
        b = tr == 'N' ? A * want : transpose(A) * want
        p = (ul == 'U') == (tr == 'N') ? 1 : n
        A[p, p] = T(d)
        x = copy(b)
        PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')
        @test isequal(x[p], 2 * want[p] / T(d))
        @test all(x[i] == want[i] for i in 1:n if i != p)
    end
    @testset "huge diagonal $T n=$n $ul$tr" for T in (Float32, Float64), n in (1, 8, 17, 70),
            ul in ('U', 'L'), tr in ('N', 'T')

        d = fill(floatmax(T), n)                       # inv(d) is subnormal
        b = T.(3:(n + 2))
        x = copy(b)
        PureBLAS.trsv!(Matrix(Diagonal(d)), x; uplo = ul, trans = tr, diag = 'N')
        @test x == b ./ d
    end
    @testset "ordinary diagonal still solves, $T n=$n $ul$tr" for T in (Float32, Float64),
            n in (1, 8, 16, 17, 70), ul in ('U', 'L'), tr in ('N', 'T')

        A = randn(T, n, n) ./ T(4n) + T(2) * I
        b = randn(T, n)
        Tm = ul == 'U' ? UpperTriangular(A) : LowerTriangular(A)
        ref = tr == 'N' ? Tm \ b : transpose(Tm) \ b
        x = copy(b); PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')
        @test x ≈ ref
    end
end

@testitem "edge L2: trsv fused transpose sweep, upper form" begin
    using PureBLAS, LinearAlgebra
    @testset "$T n=$n unit=$unit" for T in (Float32, Float64), n in (16, 17, 23, 64, 100), unit in (false, true)
        A = randn(T, n, n) ./ T(4n) + T(2) * I
        b = randn(T, n)
        ref = unit ? transpose(UnitUpperTriangular(A)) \ b : transpose(UpperTriangular(A)) \ b
        for reg in (Val(true), Val(false))
            x = copy(b); PureBLAS._trsv_fused8_t!(true, unit, n, A, x, reg)
            @test x ≈ ref
        end
    end
end

@testitem "edge L2: matrix views with reversed columns" begin
    using PureBLAS, LinearAlgebra
    @testset "$T m=$m n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64), (m, n) in ((5, 4), (40, 33), (130, 70))
        M = randn(T, m, n); Ar = view(M, :, n:-1:1); Ad = Matrix(Ar)
        x = randn(T, n); y = randn(T, m); al = T(0.7); be = T(1.3)
        @test PureBLAS.gemv!(copy(y), Ar, x; alpha = al, beta = be) ≈ PureBLAS.gemv!(copy(y), Ad, x; alpha = al, beta = be)
        @test PureBLAS.gemv!(copy(x), Ar, y; alpha = al, beta = be, trans = 'T') ≈
            PureBLAS.gemv!(copy(x), Ad, y; alpha = al, beta = be, trans = 'T')
        G = copy(Ad); PureBLAS.ger!(al, y, x, G)
        PureBLAS.ger!(al, y, x, Ar)
        @test M[:, n:-1:1] ≈ G
    end
    @testset "triangular $T n=$n $ul$tr" for T in (Float32, Float64, ComplexF64), n in (5, 16, 40, 90),
            ul in ('U', 'L'), tr in ('N', 'T')

        M = randn(T, n, n) ./ T(4n)
        Ar = view(M, :, n:-1:1)
        for i in 1:n
            Ar[i, i] = T(2)                            # the diagonal of the reversed view
        end
        Ad = Matrix(Ar)
        b = randn(T, n)
        @test PureBLAS.trmv!(Ar, copy(b); uplo = ul, trans = tr) ≈ PureBLAS.trmv!(Ad, copy(b); uplo = ul, trans = tr)
        @test PureBLAS.trsv!(Ar, copy(b); uplo = ul, trans = tr) ≈ PureBLAS.trsv!(Ad, copy(b); uplo = ul, trans = tr)
    end
end

@testitem "edge L2: complex trsv divides where a diagonal reciprocal overflows" begin
    using PureBLAS, LinearAlgebra
    @testset "$T n=$n $ul$tr" for T in (ComplexF32, ComplexF64), n in (1, 4, 40, 300),
            ul in ('U', 'L'), tr in ('N', 'T', 'C')

        R = real(T); sub = nextfloat(zero(R), 4)       # 1/sub exceeds floatmax
        d = [isodd(j) ? T(sub, 0) : T(sub, -2sub) for j in 1:n]
        want = T.(1:n)
        b = (tr == 'C' ? conj.(d) : d) .* want         # exact: integer multiples of a subnormal
        A = Matrix(Diagonal(d))
        x = copy(b); PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')
        @test all(isfinite, x)
        @test maximum(abs.(x .- want) ./ abs.(want)) < 16eps(R)
        # The generic loop (x with a row step of 2) performs the same divisions.
        xs = view(zeros(T, 2n), 1:2:(2n)); xs .= b
        PureBLAS.trsv!(A, xs; uplo = ul, trans = tr, diag = 'N')
        @test x == xs
    end
end

@testitem "edge L2 dual: trsv with a diagonal whose reciprocal partial overflows" setup = [EdgeL2] begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    using ForwardDiff: Dual, value, partials
    same(a, b) = a == b || (isnan(a) && isnan(b))
    @testset "$V n=$n $ul$tr" for V in (Float32, Float64), n in (1, 5, 40), ul in ('U', 'L'), tr in ('N', 'T')
        v = V === Float32 ? 1.0f-25 : 1.0e-160         # 1/v is fine, 1/v² overflows
        xv = V === Float32 ? 1.0f-30 : 1.0e-200
        A = [i == j ? Dual{Nothing}(v, one(V)) : Dual{Nothing}(zero(V), zero(V)) for i in 1:n, j in 1:n]
        b = [Dual{Nothing}(xv * j, zero(V)) for j in 1:n]
        x = copy(b); PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')        # pair kernels
        xs = view(zeros(eltype(b), 2n), 1:2:(2n)); xs .= b
        PureBLAS.trsv!(A, xs; uplo = ul, trans = tr, diag = 'N')                    # generic loop
        @test all(same.(value.(x), value.(xs)))
        @test all(same.(partials.(x, 1), partials.(xs, 1)))
        if pkgversion(ForwardDiff) >= v"1"             # its quotient rule does not square the divisor
            @test all(isfinite, value.(x)) && all(isfinite, partials.(x, 1))
            @test value.(x) ≈ [xv * j / v for j in 1:n]
            @test partials.(x, 1) ≈ [-(xv * j / v) / v for j in 1:n]
        end
    end
    @testset "subnormal value $ul$tr" for ul in ('U', 'L'), tr in ('N', 'T')
        n = 6; sub = nextfloat(0.0, 4)
        A = [i == j ? Dual{Nothing}(sub, 0.0) : Dual{Nothing}(0.0, 0.0) for i in 1:n, j in 1:n]
        x = [Dual{Nothing}(sub * j, 0.0) for j in 1:n]
        PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')
        @test value.(x) == Float64.(1:n)
    end
end

@testitem "edge L2: ger leaves a zero-coefficient column untouched on every arm" setup = [EdgeL2] begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    using ForwardDiff: Dual, value
    @testset "real $T NP=$NP m=$m" for T in (Float32, Float64), NP in (1, 2, 4, 8), m in (5, 64, 67)
        n = 2NP + 3
        x = randn(T, m); x[1] = T(NaN); x[3] = T(Inf)
        y = randn(T, n); y[2] = zero(T); y[n] = zero(T)
        A0 = randn(T, m, n); A0[1, 2] = -zero(T)
        α = T(0.7)
        A = copy(A0); PureBLAS._ger_panel_driver!(m, n, α, x, y, A, Val(NP))
        @test bits(A[:, 2]) == bits(A0[:, 2])
        @test bits(A[:, n]) == bits(A0[:, n])
        fin = [i for i in 1:m if isfinite(x[i])]
        ref = A0 .+ α .* x .* transpose(y)
        @test A[fin, :] ≈ ref[fin, :]
    end
    @testset "complex $T np=$np cj=$cj m=$m" for T in (ComplexF32, ComplexF64), np in (2, 4, 8),
            cj in (false, true), m in (5, 64, 67)

        n = 2np + 3
        x = randn(T, m); x[1] = T(NaN, 0); x[3] = T(Inf, 0)
        y = randn(T, n); y[2] = zero(T); y[n] = zero(T)
        A0 = randn(T, m, n); A0[1, 2] = T(-0.0, -0.0)
        α = T(0.7, -0.3)
        A = copy(A0); PureBLAS._ger_paneldrv_cmplx!(m, n, α, x, y, A, cj, np)
        @test bits(A[:, 2]) == bits(A0[:, 2])
        @test bits(A[:, n]) == bits(A0[:, n])
        fin = [i for i in 1:m if isfinite(x[i])]
        ref = A0 .+ α .* x .* transpose(cj ? conj.(y) : y)
        @test A[fin, :] ≈ ref[fin, :]
    end
    @testset "public ger! $T m=$m" for T in (Float32, Float64, ComplexF32, ComplexF64), m in (7, 96, 100)
        n = 12
        x = randn(T, m); x[1] = T(Inf)
        y = randn(T, n); y[3] = zero(T)
        A0 = randn(T, m, n); A0[2, 3] = -zero(T)
        A = copy(A0); PureBLAS.ger!(one(T), x, y, A)
        @test bits(A[:, 3]) == bits(A0[:, 3])
        @test A[2:m, :] ≈ (A0 .+ x .* transpose(y))[2:m, :]
        # x with a row step of 2: the generic loop
        xs = view(zeros(T, 2m), 1:2:(2m)); xs .= x
        A = copy(A0); PureBLAS.ger!(one(T), xs, y, A)
        @test bits(A[:, 3]) == bits(A0[:, 3])
    end
    @testset "dual pair panel np=$np m=$m" for np in (2, 4, 8), m in (5, 64, 67)
        n = 2np + 3
        x = dmk(Float64, 1, m); y = dmk(Float64, 1, n); A0 = dmk(Float64, 1, m, n)
        y[2] = Dual{Nothing}(0.0, 0.0)                 # exactly zero: the column is skipped
        y[3] = dz(Float64, 1)                          # zero value, live partial: the column is updated
        α = Dual{Nothing}(0.7, 0.3)
        A = copy(A0); PureBLAS._ger_paneldrv_cmplx!(m, n, α, x, y, A, false, np)
        @test flat(A[:, 2]) == flat(A0[:, 2])
        ref = [A0[i, j] + α * y[j] * x[i] for i in 1:m, j in 1:n]
        @test flat(A) ≈ flat(ref)
        @test flat(A[:, 3]) != flat(A0[:, 3])
    end
    # An infinite VALUE stays infinite in the vector body and in the scalar tail alike.
    @testset "dual pair panel keeps an infinite value, np=$np m=$m" for np in (2, 4), m in (64, 67)
        n = 2np
        x = dmk(Float64, 1, m); y = dmk(Float64, 1, n); A0 = dmk(Float64, 1, m, n)
        x[1] = Dual{Nothing}(Inf, 0.0); x[m] = Dual{Nothing}(-Inf, 0.0)
        α = Dual{Nothing}(0.7, 0.3)
        A = copy(A0); PureBLAS._ger_paneldrv_cmplx!(m, n, α, x, y, A, false, np)
        ref = [A0[i, j] + α * y[j] * x[i] for i in 1:m, j in 1:n]
        @test value.(A[1, :]) == value.(ref[1, :])
        @test value.(A[m, :]) == value.(ref[m, :])
        @test !any(isnan, value.(A))
    end
    @testset "per-column arm past the cache, $T cj=$cj m=$m" for T in (ComplexF32, ComplexF64), cj in (false, true), m in (1, 7, 40)
        n = 5; α = T(0.7, -0.3); x = randn(T, m); y = randn(T, n); A0 = randn(T, m, n)
        A = copy(A0); PureBLAS._ger_cmplx_percol!(m, n, α, x, y, A, cj, Val(true))
        @test A ≈ A0 .+ α .* x .* transpose(cj ? conj.(y) : y)
    end
end

@testitem "edge L2 dual: a zero value with live partials is never skipped" setup = [EdgeL2] begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    using ForwardDiff: Dual, value, partials
    near(a, b) = isapprox(flat(a), flat(b); rtol = 1.0e-9, atol = 1.0e-9)
    @testset "N=$N" for N in (1, 3)
        V = Float64; m = 9; n = 7; k = 2; kl = 2; ku = 1
        A = dmk(V, N, m, n); x = dmk(V, N, n); y = dmk(V, N, m)
        x[2] = dz(V, N); y[3] = dz(V, N)
        S = dmk(V, N, n, n); w = dmk(V, N, n); w[2] = dz(V, N); u = dmk(V, N, n); u[3] = dz(V, N)
        Sf = [i <= j ? S[i, j] : S[j, i] for i in 1:n, j in 1:n]
        Sb = [abs(i - j) <= k ? Sf[i, j] : zero(Sf[i, j]) for i in 1:n, j in 1:n]
        AP = packU(S)
        ABs = zeros(eltype(S), k + 1, n)
        for j in 1:n, i in max(1, j - k):j
            ABs[k + 1 + i - j, j] = S[i, j]
        end
        Gb = [(i - j <= kl && j - i <= ku) ? A[i, j] : zero(A[i, j]) for i in 1:m, j in 1:n]
        ABg = zeros(eltype(A), kl + ku + 1, n)
        for j in 1:n, i in max(1, j - ku):min(m, j + kl)
            ABg[ku + 1 + i - j, j] = A[i, j]
        end
        α = Dual{Nothing}(1.3, ntuple(i -> 0.1i, N)); β = Dual{Nothing}(0.7, ntuple(i -> -0.2i, N))
        zα = dz(V, N); oneβ = Dual{Nothing}(1.0, ntuple(i -> 0.3i, N))
        Ar = randn(m, n)                                # real matrix with dual vectors: the generic loop
        @testset "alpha, beta case $c" for (c, ab) in enumerate(((α, β), (zα, β), (α, zα), (α, oneβ), (zα, zα)))
            a, b = ab
            @test near(PureBLAS.gemv!(copy(y), A, x; alpha = a, beta = b), a .* naive_mv(A, x) .+ b .* y)
            @test near(PureBLAS.gemv!(copy(x), A, y; alpha = a, beta = b, trans = 'T'), a .* naive_mtv(A, y) .+ b .* x)
            @test near(PureBLAS.gemv!(copy(y), Ar, x; alpha = a, beta = b), a .* naive_mv(Ar, x) .+ b .* y)
            @test near(PureBLAS.gemv!(copy(x), Ar, y; alpha = a, beta = b, trans = 'T'), a .* naive_mtv(Ar, y) .+ b .* x)
            @test near(PureBLAS.ger!(a, y, x, copy(A)), [A[i, j] + a * x[j] * y[i] for i in 1:m, j in 1:n])
            sref = a .* naive_mv(Sf, w) .+ b .* u
            @test near(PureBLAS.symv!(copy(u), S, w; uplo = 'U', alpha = a, beta = b), sref)
            @test near(PureBLAS.hemv!(copy(u), S, w; uplo = 'U', alpha = a, beta = b), sref)
            @test near(PureBLAS.spmv!(copy(u), AP, w; uplo = 'U', alpha = a, beta = b), sref)
            @test near(PureBLAS.hpmv!(copy(u), AP, w; uplo = 'U', alpha = a, beta = b), sref)
            bref = a .* naive_mv(Sb, w) .+ b .* u
            @test near(PureBLAS.sbmv!(copy(u), ABs, w; uplo = 'U', alpha = a, beta = b), bref)
            @test near(PureBLAS.hbmv!(copy(u), ABs, w; uplo = 'U', alpha = a, beta = b), bref)
            @test near(PureBLAS.gbmv!(copy(y), ABg, x, m, kl, ku; alpha = a, beta = b), a .* naive_mv(Gb, x) .+ b .* y)
            @test near(
                PureBLAS.gbmv!(copy(x), ABg, y, m, kl, ku; trans = 'T', alpha = a, beta = b),
                a .* naive_mtv(Gb, y) .+ b .* x
            )
            r1 = packU([S[i, j] + a * w[i] * w[j] for i in 1:n, j in 1:n])
            @test near(PureBLAS.spr!(a, w, copy(AP); uplo = 'U'), r1)
            @test near(PureBLAS.hpr!(a, w, copy(AP); uplo = 'U'), r1)
            w2 = copy(u); w2[2] = dz(V, N)              # both vectors zero-valued at one index
            r2 = packU([S[i, j] + a * w[i] * w2[j] + a * w2[i] * w[j] for i in 1:n, j in 1:n])
            @test near(PureBLAS.spr2!(a, w, w2, copy(AP); uplo = 'U'), r2)
            @test near(PureBLAS.hpr2!(a, w, w2, copy(AP); uplo = 'U'), r2)
        end
    end
end

@testitem "edge L2 dual: triangular routines, strided matrix views, long solves" setup = [EdgeL2] begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    using ForwardDiff: Dual, value, partials
    near(a, b) = isapprox(flat(a), flat(b); rtol = 1.0e-8, atol = 1.0e-8)
    @testset "N=$N n=$n" for N in (1, 3), n in (6, 20)
        k = 3
        Tri = dmk(Float64, N, n, n) ./ (4n)
        for i in 1:n
            Tri[i, i] = Dual{Nothing}(2.0, ntuple(j -> 0.1j, N))
        end
        U = [i <= j ? Tri[i, j] : zero(Tri[i, j]) for i in 1:n, j in 1:n]
        Ub = [(i <= j && j - i <= k) ? Tri[i, j] : zero(Tri[i, j]) for i in 1:n, j in 1:n]
        AP = packU(Tri)
        AB = zeros(eltype(Tri), k + 1, n)
        for j in 1:n, i in max(1, j - k):j
            AB[k + 1 + i - j, j] = Tri[i, j]
        end
        x = dmk(Float64, N, n)
        for tr in ('N', 'T')
            mul(M, v) = tr == 'N' ? naive_mv(M, v) : naive_mtv(M, v)
            @test near(PureBLAS.trmv!(Tri, copy(x); uplo = 'U', trans = tr), mul(U, x))
            @test near(mul(U, PureBLAS.trsv!(Tri, copy(x); uplo = 'U', trans = tr)), x)
            @test near(PureBLAS.tpmv!(AP, copy(x); uplo = 'U', trans = tr), mul(U, x))
            @test near(mul(U, PureBLAS.tpsv!(AP, copy(x); uplo = 'U', trans = tr)), x)
            @test near(PureBLAS.tbmv!(AB, copy(x); uplo = 'U', trans = tr), mul(Ub, x))
            @test near(mul(Ub, PureBLAS.tbsv!(AB, copy(x); uplo = 'U', trans = tr)), x)
        end
    end
    @testset "pair kernels on a strided matrix view, m=$m n=$n" for (m, n) in ((5, 4), (33, 17), (70, 40))
        big = dmk(Float64, 1, m + 3, 2n); big0 = copy(big)
        Av = view(big, 2:(m + 1), 1:2:(2n)); Ad = Matrix(Av)
        x = dmk(Float64, 1, n); y = dmk(Float64, 1, m)
        α = Dual{Nothing}(0.7, 0.3); β = Dual{Nothing}(1.1, -0.2)
        @test near(PureBLAS.gemv!(copy(y), Av, x; alpha = α, beta = β), α .* naive_mv(Ad, x) .+ β .* y)
        @test near(PureBLAS.gemv!(copy(x), Av, y; alpha = α, beta = β, trans = 'T'), α .* naive_mtv(Ad, y) .+ β .* x)
        PureBLAS.ger!(α, y, x, Av)
        @test near(Matrix(Av), [Ad[i, j] + α * x[j] * y[i] for i in 1:m, j in 1:n])
        outside = trues(m + 3, 2n); outside[2:(m + 1), 1:2:(2n)] .= false
        @test flat(big[outside]) == flat(big0[outside])
    end
    @testset "trsv longer than the reciprocal buffer, $ul$tr" for ul in ('U', 'L'), tr in ('N', 'T')
        n = 520
        Tri = dmk(Float64, 1, n, n) ./ (4n)
        for i in 1:n
            Tri[i, i] = Dual{Nothing}(2.0, 0.1)
        end
        b = dmk(Float64, 1, n)
        x = PureBLAS.trsv!(Tri, copy(b); uplo = ul, trans = tr)
        xs = view(zeros(eltype(b), 2n), 1:2:(2n)); xs .= b
        PureBLAS.trsv!(Tri, xs; uplo = ul, trans = tr)
        @test near(x, xs)
    end
end

@testitem "edge L2: real banded 'C' is 'T'" begin
    using PureBLAS, LinearAlgebra
    @testset "$T" for T in (Float32, Float64)
        n = 64; kl = 20; ku = 17; k = 20
        AB = randn(T, kl + ku + 1, n); x = randn(T, n); y0 = randn(T, n)
        yT = PureBLAS.gbmv!(copy(y0), AB, x, n, kl, ku; trans = 'T', alpha = T(0.7), beta = T(1.3))
        yC = PureBLAS.gbmv!(copy(y0), AB, x, n, kl, ku; trans = 'C', alpha = T(0.7), beta = T(1.3))
        @test yC == yT
        for ul in ('U', 'L'), dg in ('N', 'U')
            ABt = randn(T, k + 1, n) ./ T(4k)
            ABt[ul == 'U' ? k + 1 : 1, :] .= T(2)
            @test PureBLAS.tbmv!(ABt, copy(x); uplo = ul, trans = 'C', diag = dg) ==
                PureBLAS.tbmv!(ABt, copy(x); uplo = ul, trans = 'T', diag = dg)
            @test PureBLAS.tbsv!(ABt, copy(x); uplo = ul, trans = 'C', diag = dg) ==
                PureBLAS.tbsv!(ABt, copy(x); uplo = ul, trans = 'T', diag = dg)
        end
    end
end

@testitem "edge L2: hbmv ignores an imaginary part stored on the diagonal" begin
    using PureBLAS, LinearAlgebra
    @testset "$T uplo=$ul" for T in (ComplexF32, ComplexF64), ul in ('U', 'L')
        n = 40; k = 5; dr = ul == 'U' ? k + 1 : 1
        AB = randn(T, k + 1, n)                        # the diagonal row carries imaginary parts
        ABr = copy(AB); ABr[dr, :] .= real.(AB[dr, :])
        H = zeros(T, n, n)
        for j in 1:n
            H[j, j] = real(AB[dr, j])
            for i in (ul == 'U' ? (max(1, j - k):(j - 1)) : ((j + 1):min(n, j + k)))
                a = ul == 'U' ? AB[k + 1 + i - j, j] : AB[1 + i - j, j]
                H[i, j] = a; H[j, i] = conj(a)
            end
        end
        x = randn(T, n); y0 = randn(T, n); al = T(0.7, -0.2); be = T(1.1, 0.4)
        ref = al .* (H * x) .+ be .* y0
        y1 = PureBLAS.hbmv!(copy(y0), AB, x; uplo = ul, alpha = al, beta = be)
        @test y1 == PureBLAS.hbmv!(copy(y0), ABr, x; uplo = ul, alpha = al, beta = be)
        @test y1 ≈ ref
        xs = view(zeros(T, 2n), 1:2:(2n)); xs .= x     # row step 2: the generic loop
        @test PureBLAS.hbmv!(copy(y0), AB, xs; uplo = ul, alpha = al, beta = be) ≈ ref
    end
end

@testitem "edge L2: empty shapes, NaN propagation in gemv, complex gemv tier" begin
    using PureBLAS, LinearAlgebra
    # The native gemv!/gbmv! define an empty product as zero: y := beta*y.
    @testset "empty $T $tr m=$m n=$n" for T in (Float32, Float64, ComplexF64), tr in ('N', 'T'),
            (m, n) in ((0, 5), (5, 0), (0, 0))

        xl, yl = tr == 'N' ? (n, m) : (m, n)
        y0 = T.(1:yl)
        @test PureBLAS.gemv!(copy(y0), zeros(T, m, n), ones(T, xl); alpha = T(2), beta = T(3), trans = tr) == 3 .* y0
        @test PureBLAS.gemv!(copy(y0), zeros(T, m, n), ones(T, xl); alpha = T(2), beta = zero(T), trans = tr) == zero(y0)
        @test PureBLAS.gbmv!(copy(y0), zeros(T, 3, n), ones(T, xl), m, 1, 1; trans = tr, alpha = T(2), beta = T(3)) == 3 .* y0
    end
    @testset "order zero $T" for T in (Float64, ComplexF64)
        e = T[]; E = zeros(T, 0, 0)
        @test isempty(PureBLAS.trmv!(E, copy(e)))
        @test isempty(PureBLAS.trsv!(E, copy(e)))
        @test isempty(PureBLAS.symv!(copy(e), E, e))
        @test size(PureBLAS.ger!(one(T), e, e, copy(E))) == (0, 0)
        @test size(PureBLAS.ger!(one(T), ones(T, 3), e, zeros(T, 3, 0))) == (3, 0)
    end
    # A NaN in column j reaches y for a zero x[j] on the kernel route and on the generic loop alike.
    @testset "gemv with a zero x[j] and NaN in column j" begin
        A = randn(6, 5); A[2, 3] = NaN
        x = randn(5); x[3] = 0
        yk = PureBLAS.gemv!(zeros(6), A, x)                        # unit-stride kernels
        yg = PureBLAS.gemv!(zeros(6), A, Float32.(x))              # mixed element types: generic loop
        @test isnan(yk[2]) && isnan(yg[2])
        @test all(isfinite, yk[[1, 3, 4, 5, 6]]) && all(isfinite, yg[[1, 3, 4, 5, 6]])
    end
    # The large-matrix complex gemv-N tier compares its knob with two values; for a Float64 real type
    # the default must be one of them.
    W = PureBLAS._vwidth(Float64)
    @test PureBLAS._cgemvn_nc_big() in (3W ÷ 2, W)
    # A between 2·L2 and L3/2 (where the host has that range) takes the W-column panel on a host whose W
    # exceeds the shipping width; the result is the column sum either way. n is not a multiple of W.
    n = isqrt(3 * PureBLAS._L2_BYTES ÷ 16) + 3
    A = randn(ComplexF64, n, n); x = randn(ComplexF64, n); y0 = randn(ComplexF64, n)
    α = 0.7 - 0.3im; β = -0.4 + 1.1im
    yref = β .* y0
    for j in 1:n
        yref .+= (α * x[j]) .* view(A, :, j)
    end
    @test PureBLAS.gemv!(copy(y0), A, x; alpha = α, beta = β) ≈ yref rtol = 1.0e-12
end

@testitem "edge L2: dual trmv! and gemv! 'T' are type stable" tags = [:checks] begin
    using StrictModeTest, StrictMode, PureBLAS, ForwardDiff
    using ForwardDiff: Dual
    if !StrictMode.checks_enabled()
        @info "StrictMode checks disabled — skipping"
        @test_skip StrictMode.checks_enabled()
    else
        bk = PureBLAS.DEFAULT_BACKEND
        n = 300
        Ad = Dual{Nothing}.(randn(n, n), randn(n, n)); xd = Dual{Nothing}.(randn(n), randn(n)); yd = Dual{Nothing}.(randn(n), randn(n))
        ad = Dual{Nothing}(1.7, 0.3)
        @test_typestable PureBLAS.trmv!(bk, Ad, xd; uplo = 'U')
        @test_typestable PureBLAS.gemv!(bk, yd, Ad, xd; alpha = ad, beta = ad, trans = 'T')
        @test true
    end
end
