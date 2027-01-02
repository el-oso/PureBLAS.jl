# Edge cases of the nonsymmetric eigenvalue routines (gebal/gehrd/orghr/ormhr/hseqr/trevc/geev/gees,
# trexc/trsen/trsyl): large matrices that take the multishift QR path, convergence failure, argument
# checks, option letters, empty input, views and dual numbers.

@testmodule EdgeGeev begin
    using LinearAlgebra
    export cvecs, setdist, hasiso, quasitri

    # Complex eigenvector matrix from dgeev's real-packed layout (a pair occupies two columns: re, im).
    function cvecs(VR::AbstractMatrix{T}, wi::AbstractVector) where {T <: Real}
        n = size(VR, 1)
        V = zeros(Complex{T}, n, n)
        j = 1
        while j <= n
            if iszero(wi[j])
                V[:, j] .= VR[:, j]
                j += 1
            else
                V[:, j] .= complex.(VR[:, j], VR[:, j + 1])
                V[:, j + 1] .= complex.(VR[:, j], .-VR[:, j + 1])
                j += 2
            end
        end
        return V
    end

    # Two-sided distance between two eigenvalue sets: every value of one has a partner in the other.
    oneside(a, b) = maximum(x -> minimum(y -> abs(x - y), b), a)
    setdist(a, b) = max(oneside(a, b), oneside(b, a))

    # A dense matrix whose first column and last row are zero off the diagonal, so balancing isolates
    # two eigenvalues (ilo > 1 or ihi < n).
    function hasiso(rng, n)
        A = randn(rng, n, n)
        A[2:n, 1] .= 0
        A[n, 1:(n - 1)] .= 0
        return A
    end

    # Real Schur form with diagonal 1:n and standardized 2×2 blocks starting at the rows in `blocks`.
    function quasitri(rng, n, blocks)
        M = triu(randn(rng, n, n), 1) + Diagonal(1.0:n)
        for k in blocks
            M[k + 1, k + 1] = M[k, k]
            M[k, k + 1] = 1.5
            M[k + 1, k] = -0.5
        end
        return M
    end
end

@testitem "geev n > 200: eigenvalues and eigenvectors through the multishift path" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(20261230)
    @test P._LAQR_NMIN == 200          # the sizes below are chosen to exceed it
    for n in (201, 256, 600)
        A = randn(rng, n, n)
        nrm = opnorm(A, 1)
        ref = eigvals(A)
        wr, wi, _, _ = P.geev!('N', 'N', copy(A))
        @test setdist(complex.(wr, wi), ref) <= 1.0e-8 * nrm
        @test sum(wr) ≈ tr(A) atol = 1.0e-9 * nrm * n
        @test abs(sum(wi)) <= 1.0e-9 * nrm * n
        wr2, wi2, _, VR = P.geev!('N', 'V', copy(A))
        w2 = complex.(wr2, wi2)
        @test setdist(w2, ref) <= 1.0e-8 * nrm
        V = cvecs(VR, wi2)
        @test opnorm(A * V - V * Diagonal(w2), 1) <= 1.0e-9 * nrm * n
        @test all(j -> isapprox(norm(view(V, :, j)), 1; atol = 1.0e-10), 1:n)
    end
    # Isolated eigenvalues: the active block is smaller than the matrix and still above the threshold.
    n = 260
    A = hasiso(rng, n)
    ilo, ihi, _ = P.gebal!(copy(A); job = 'B')
    @test ilo > 1 || ihi < n
    @test ihi - ilo + 1 > P._LAQR_NMIN
    wr, wi, _, VR = P.geev!('N', 'V', copy(A))
    w = complex.(wr, wi)
    @test setdist(w, eigvals(A)) <= 1.0e-8 * opnorm(A, 1)
    V = cvecs(VR, wi)
    @test opnorm(A * V - V * Diagonal(w), 1) <= 1.0e-9 * opnorm(A, 1) * n
end

@testitem "gees n > 200: real Schur form and Schur vectors through the multishift path" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(77)
    for A in (randn(rng, 201, 201), randn(rng, 256, 256), randn(rng, 600, 600), hasiso(rng, 260))
        n = size(A, 1)
        nrm = opnorm(A, 1)
        T, Z, w = P.gees!('V', copy(A))
        @test istriu(T, -1)
        @test opnorm(Z' * Z - I, 1) <= 1.0e-11 * n
        @test opnorm(Z * T * Z' - A, 1) <= 1.0e-11 * nrm * n
        @test setdist(w, eigvals(A)) <= 1.0e-8 * nrm
        # w agrees with the diagonal blocks of T: a real eigenvalue sits on the diagonal, and no two
        # consecutive subdiagonal entries are nonzero.
        @test all(k -> iszero(T[k + 1, k]) || iszero(T[k + 2, k + 1]), 1:(n - 2))
        @test all(k -> !iszero(imag(w[k])) || isapprox(real(w[k]), T[k, k]; atol = 1.0e-10 * nrm), 1:n)
        T2, _, w2 = P.gees!('N', copy(A))
        @test istriu(T2, -1)
        @test setdist(w2, eigvals(A)) <= 1.0e-8 * nrm
    end
end

@testitem "geev/gees n > 200 on graded, clustered, Grcar, companion and near-defective matrices" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(33)
    grcar(n) = [j == i - 1 ? -1.0 : (i <= j <= i + 3 ? 1.0 : 0.0) for i in 1:n, j in 1:n]
    function companion(n)
        C = zeros(n, n)
        for i in 2:n
            C[i, i - 1] = 1.0
        end
        C[:, n] .= randn(rng, n)
        return C
    end
    function cases(n)
        Q = Matrix(qr(randn(rng, n, n)).Q)
        d = exp10.(range(-6, 6; length = n))
        return (
            "graded" => d .* randn(rng, n, n) ./ d',
            "graded rows" => d .* randn(rng, n, n),
            "clustered" => Q * (Diagonal(1 .+ 1.0e-9 .* randn(rng, n)) + triu(randn(rng, n, n), 1)) * Q',
            "Grcar" => grcar(n),
            "companion" => companion(n),
            "near-defective" => Q * (Bidiagonal(fill(2.0, n), ones(n - 1), :U) + 1.0e-10 .* randn(rng, n, n)) * Q',
        )
    end
    # Both parameter sets of the multishift driver (`_EXPINT[18]`), each with and without the alias-free copy.
    try
        for lap in (0, 1), inplace in (0, 1), n in (256, 301, 600), (name, A) in cases(n)
            P._EXPINT[18] = lap; P._EXPINT[19] = inplace
            nrm = opnorm(A, 1)
            wr, wi, _, _ = P.geev!('N', 'N', copy(A))                 # throws if the iteration fails
            @test all(isfinite, wr) && all(isfinite, wi)
            @test abs(sum(wr) - tr(A)) <= 1.0e-10 * n * nrm
            @test abs(sum(wi)) <= 1.0e-10 * n * nrm
            T, Z, w = P.gees!('V', copy(A))
            @test istriu(T, -1)
            @test opnorm(Z' * Z - I, 1) <= 1.0e-11 * n
            @test opnorm(Z * T * Z' - A, 1) <= 1.0e-11 * n * nrm
            @test abs(sum(w) - tr(A)) <= 1.0e-10 * n * nrm
        end
    finally
        P._EXPINT[18] = 0; P._EXPINT[19] = 0
    end
end

@testitem "hseqr from gehrd/orghr returns a Schur form with a clean lower triangle" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(5)
    # No manual cleanup of the reflectors gehrd! leaves below the subdiagonal: hseqr!('S') returns a
    # matrix that is upper (quasi-)triangular in every entry. n = 230 takes the multishift path.
    for T in (Float64, ComplexF64), n in (10, 230)
        T <: Complex && n > 100 && continue
        A = randn(rng, T, n, n)
        H = copy(A); tau = zeros(T, n - 1)
        P.gehrd!(H, 1, n, tau)
        Q = copy(H); P.orghr!(Q, 1, n, tau)
        w = zeros(Complex{real(T)}, n)
        info = P.hseqr!('S', 'V', H, 1, n, w, Q)
        @test iszero(info)
        @test istriu(H, T <: Complex ? 0 : -1)
        @test opnorm(Q * H * Q' - A, 1) <= 1.0e-11 * opnorm(A, 1) * n
        @test opnorm(Q' * Q - I, 1) <= 1.0e-11 * n
    end
end

@testitem "geev/gees/hseqr: a QR iteration that does not converge is reported" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    n = 3
    for T in (Float64, ComplexF64)
        A0 = fill(T(NaN), n, n)
        @test_throws LAPACKException P.gees!('N', copy(A0))
        @test_throws LAPACKException P.gees!('V', copy(A0))
        @test P._gees_info!('V', copy(A0), zeros(Complex{real(T)}, n), zeros(T, n, n), zeros(real(T), n)) > 0
        H = triu(copy(A0), -1)
        w = zeros(Complex{real(T)}, n)
        @test P.hseqr!('E', 'N', H, 1, n, w, zeros(T, n, 0)) > 0
    end
    # geev balances with job = 'B', which rejects NaN before the iteration starts.
    @test_throws ArgumentError P.geev!('N', 'V', fill(NaN, n, n))
    # The same internals report info = 0 for a healthy matrix.
    A = [2.0 1.0; -1.0 3.0]; Z = zeros(2, 2); sc = zeros(2)
    @test iszero(last(P._geev_info!('B', 'N', 'V', copy(A), zeros(2), zeros(2), Z, Z, sc)))
    @test iszero(P._gees_info!('V', copy(A), zeros(ComplexF64, 2), Z, sc))
    Zc = complex(Z); w = zeros(ComplexF64, 2)
    @test iszero(last(P._geev_info!('B', 'N', 'V', complex(A), w, Zc, Zc, sc)))
    @test iszero(P._gees_info!('V', complex(A), w, Zc, sc))
end

@testitem "nonsymmetric eigen routines: bad arguments throw before any write" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(3)
    n = 5
    A = randn(rng, n, n); A0 = copy(A)
    z(k...) = zeros(k...)
    # geev!/gees! output sizes
    @test_throws DimensionMismatch P.geev!('N', 'N', A, z(n - 1), z(n), z(n, 0), z(n, 0), z(n))
    @test_throws DimensionMismatch P.geev!('N', 'N', A, z(n), z(n - 1), z(n, 0), z(n, 0), z(n))
    @test_throws DimensionMismatch P.geev!('N', 'V', A, z(n), z(n), z(n, 0), z(n, n - 1), z(n))
    @test_throws DimensionMismatch P.geev!('N', 'N', A, z(n), z(n), z(n, 0), z(n, 0), z(n - 1))
    @test_throws "eigenvalue vectors need length" P.geev!('N', 'N', A, z(n - 1), z(n), z(n, 0), z(n, 0), z(n))
    @test_throws DimensionMismatch P.gees!('V', A, z(ComplexF64, n - 1), z(n, n), z(n))
    @test_throws DimensionMismatch P.gees!('V', A, z(ComplexF64, n), z(n - 1, n), z(n))
    Ac = complex.(A); Ac0 = copy(Ac)
    @test_throws DimensionMismatch P.geev!('N', 'V', Ac, z(ComplexF64, n - 1), z(ComplexF64, n, 0), z(ComplexF64, n, n), z(n))
    @test Ac == Ac0
    # hseqr!
    w = z(ComplexF64, n)
    H = triu(A, -1); H0 = copy(H)
    @test_throws ArgumentError P.hseqr!('S', 'N', H, 0, n, w, z(n, 0))
    @test_throws ArgumentError P.hseqr!('S', 'N', H, 1, n + 1, w, z(n, 0))
    @test_throws ArgumentError P.hseqr!('S', 'N', H, 4, 2, w, z(n, 0))
    @test_throws DimensionMismatch P.hseqr!('S', 'N', H, 1, n, z(ComplexF64, n - 1), z(n, 0))
    @test_throws DimensionMismatch P.hseqr!('S', 'V', H, 1, n, w, z(n, n - 1))
    @test_throws DimensionMismatch P.hseqr!('S', 'I', H, 1, n, w, z(n - 1, n - 1))
    @test H == H0
    # gehrd!/orghr!/ormhr!
    tau = z(n - 1)
    @test_throws ArgumentError P.gehrd!(A, 0, n, tau)
    @test_throws ArgumentError P.gehrd!(A, 1, n + 1, tau)
    @test_throws "need 1 ≤ ilo ≤ ihi ≤ n" P.gehrd!(A, 3, 2, tau)
    @test_throws ArgumentError P.orghr!(A, 0, n, tau)
    @test_throws ArgumentError P.orghr!(A, 1, n + 1, tau)
    @test_throws DimensionMismatch P.orghr!(A, 1, n, z(n - 2))
    C = randn(rng, n, 3); C0 = copy(C)
    @test_throws ArgumentError P.ormhr!('X', 'N', 1, n, A, tau, C)
    @test_throws ArgumentError P.ormhr!('L', 'X', 1, n, A, tau, C)
    @test_throws ArgumentError P.ormhr!('L', 'N', 0, n, A, tau, C)
    @test_throws DimensionMismatch P.ormhr!('R', 'N', 1, n, A, tau, C)       # C has 3 columns, Q is 5×5
    @test_throws ArgumentError P.ormhr!('L', 'T', 1, n, Ac, z(ComplexF64, n - 1), complex.(C))
    @test C == C0
    @test P.ormhr!('l', 'n', 1, n, A, tau, copy(C)) == P.ormhr!('L', 'N', 1, n, A, tau, copy(C))
    # gebak!
    V = randn(rng, n, n); V0 = copy(V)
    sc = ones(n)
    @test_throws ArgumentError P.gebak!('B', 'R', 0, n, sc, V)
    @test_throws ArgumentError P.gebak!('B', 'R', 1, n + 1, sc, V)
    @test_throws DimensionMismatch P.gebak!('B', 'R', 1, n, ones(n - 1), V)
    bad = ones(n); bad[1] = n + 3                # a permutation entry that is not a row of V
    @test_throws ArgumentError P.gebak!('P', 'R', 2, n, bad, V)
    @test_throws ArgumentError P.gebak!('B', 'R', 2, n, bad, V)
    @test P.gebak!('S', 'R', 2, n, bad, copy(V)) == V       # 'S' does not read the permutation entry
    @test V == V0
    # trevc! with back-transformation needs the full Schur-vector matrix
    Tq = triu(A)
    @test_throws DimensionMismatch P.trevc!('R', 'B', Tq, z(n, 0), z(n, n - 1))
    @test_throws DimensionMismatch P.trevc!('R', 'B', Tq, z(n, 0), z(n - 1, n))
    @test_throws DimensionMismatch P.trevc!('R', 'A', Tq, z(n, 0), z(n, n - 1))
    # trexc!/trsen! with a Q of the wrong size
    Tq0 = copy(Tq)
    @test_throws DimensionMismatch P.trexc!('V', Tq, z(2, 2), 1, 3)
    @test_throws DimensionMismatch P.trsen!('N', 'V', [true, false, true, false, false], Tq, z(n, n - 1))
    @test Tq == Tq0
    @test A == A0
    # trsyl!: the complex routine has no plain transpose
    Tc = triu(randn(rng, ComplexF64, 3, 3)); Cc = randn(rng, ComplexF64, 3, 3)
    @test_throws ArgumentError P.trsyl!('T', 'N', 1, Tc, Tc, copy(Cc))
    @test_throws ArgumentError P.trsyl!('N', 'T', 1, Tc, Tc, copy(Cc))
    @test_throws ArgumentError P.trsyl!('n', 'N', 1, Tc, Tc, copy(Cc))
end

@testitem "nonsymmetric eigen routines: empty input" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    for T in (Float64, ComplexF64)
        E = zeros(T, 0, 0)
        @test all(isempty, P.geev!('N', 'V', copy(E)))
        Ts, Z, w = P.gees!('V', copy(E))
        @test isempty(Ts) && isempty(Z) && isempty(w)
        @test iszero(P.hseqr!('S', 'I', copy(E), 1, 0, zeros(Complex{real(T)}, 0), copy(E)))
        @test isempty(P.gehrd!(copy(E), 1, 0, T[]))
        @test isempty(P.gebak!('B', 'R', 1, 0, real(T)[], copy(E)))
        @test P.trexc!('V', copy(E), copy(E), 1, 1) == (E, E)
    end
end

@testitem "geev/gees: Float32, ComplexF32 and ComplexF64" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(9)
    n = 24
    for T in (Float32, ComplexF32, ComplexF64)
        R = real(T)
        A = randn(rng, T, n, n)
        tol = 200 * n * eps(R) * opnorm(A, 1)
        if T <: Real
            wr, wi, _, VR = P.geev!('N', 'V', copy(A))
            w = complex.(wr, wi); V = cvecs(VR, wi)
        else
            w, _, V = P.geev!('N', 'V', copy(A))
        end
        @test opnorm(A * V - V * Diagonal(w), 1) <= tol
        Ts, Z, ws = P.gees!('V', copy(A))
        @test istriu(Ts, T <: Real ? -1 : 0)
        @test opnorm(Z * Ts * Z' - A, 1) <= tol
        @test opnorm(Z' * Z - I, 1) <= 200 * n * eps(R)
        @test setdist(ws, w) <= sqrt(eps(R)) * opnorm(A, 1)
    end
end

@testitem "geev/gees on a view with a row step leave the parent's other entries alone" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(13)
    n = 12
    M = randn(rng, 2n + 1, n + 4); M0 = copy(M)
    rows = 2:2:(2n); cols = 3:(n + 2)
    A = Matrix(view(M, rows, cols))
    wr, wi, _, VR = P.geev!('N', 'V', view(M, rows, cols))
    w = complex.(wr, wi); V = cvecs(VR, wi)
    @test opnorm(A * V - V * Diagonal(w), 1) <= 1.0e-11 * opnorm(A, 1)
    @test setdist(w, eigvals(A)) <= 1.0e-9 * opnorm(A, 1)
    keep = trues(size(M)); keep[rows, cols] .= false
    @test M[keep] == M0[keep]
    copyto!(M, M0)
    Ts, Z, ws = P.gees!('V', view(M, rows, cols))
    @test opnorm(Z * Ts * Z' - A, 1) <= 1.0e-11 * opnorm(A, 1)
    @test M[keep] == M0[keep]
end

@testitem "geev!/gees! in place do not allocate at steady state" begin
    using PureBLAS, LinearAlgebra, Random
    rng = MersenneTwister(21)
    n = 32
    A0 = randn(rng, n, n); A = copy(A0)
    wr = zeros(n); wi = zeros(n); VL = zeros(n, 0); VR = zeros(n, n); sc = zeros(n)
    w = zeros(ComplexF64, n)
    fv(A, A0, wr, wi, VL, VR, sc) = (copyto!(A, A0); @allocated PureBLAS.geev!('N', 'V', A, wr, wi, VL, VR, sc))
    fs(A, A0, w, VR, sc) = (copyto!(A, A0); @allocated PureBLAS.gees!('V', A, w, VR, sc))
    fv(A, A0, wr, wi, VL, VR, sc); fv(A, A0, wr, wi, VL, VR, sc)
    fs(A, A0, w, VR, sc); fs(A, A0, w, VR, sc)
    @test iszero(fv(A, A0, wr, wi, VL, VR, sc))
    @test iszero(fs(A, A0, w, VR, sc))
end

@testitem "gebal permutation, gebak sides and jobs" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(31)
    n = 7
    # Block upper triangular after a permutation, with badly scaled rows inside the active block.
    B = randn(rng, n, n)
    B[2:n, 1] .= 0; B[n, 1:(n - 1)] .= 0
    B[3, :] .*= 1.0e4; B[:, 3] .*= 1.0e-4
    p = [4, 1, 6, 7, 2, 5, 3]
    A = B[p, p]
    for job in ('N', 'P', 'S', 'B')
        Ab = copy(A)
        ilo, ihi, scale = P.gebal!(Ab; job)
        if job === 'P' || job === 'B'
            @test ilo > 1 || ihi < n
            @test all(iszero, view(Ab, (ihi + 1):n, 1:ihi)) && all(iszero, view(Ab, ilo:n, 1:(ilo - 1)))
        else
            @test (ilo, ihi) == (1, n)
        end
        F = eigen(Ab; permute = false, scale = false)
        # Right vectors: A·(P·D·V) = (P·D·V)·Λ
        Vr = P.gebak!(job, 'R', ilo, ihi, scale, copy(F.vectors))
        @test opnorm(A * Vr - Vr * Diagonal(F.values), 1) <= 1.0e-9 * opnorm(A, 1) * opnorm(Vr, 1)
        # Left vectors of the balanced matrix transform with the inverse scaling.
        Fl = eigen(copy(transpose(Ab)); permute = false, scale = false)
        Vl = P.gebak!(job, 'L', ilo, ihi, scale, copy(Fl.vectors))
        @test opnorm(transpose(A) * Vl - Vl * Diagonal(Fl.values), 1) <= 1.0e-9 * opnorm(A, 1) * opnorm(Vl, 1)
    end
    wr, wi, _, _ = P.geev!('N', 'N', copy(A))
    @test sort(wr) ≈ sort(real.(eigvals(A))) rtol = 1.0e-8
    @test_throws ArgumentError P.gebak!('X', 'R', 1, n, ones(n), randn(rng, n, n))
    @test_throws ArgumentError P.gebak!('B', 'X', 1, n, ones(n), randn(rng, n, n))
end

@testitem "ormhr: both sides, transposed, and a partial ilo:ihi range" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(41)
    n = 8
    for T in (Float64, ComplexF64), (ilo, ihi) in ((1, n), (2, n - 2))
        A = randn(rng, T, n, n)
        H = copy(A); tau = zeros(T, n - 1)
        P.gehrd!(H, ilo, ihi, tau)
        Q = copy(H); P.orghr!(Q, ilo, ihi, tau)
        @test opnorm(Q' * Q - I, 1) <= 1.0e-12 * n
        H0 = copy(H)
        CL = randn(rng, T, n, 3); CR = randn(rng, T, 4, n)
        @test P.ormhr!('L', 'N', ilo, ihi, H, tau, copy(CL)) ≈ Q * CL
        @test P.ormhr!('L', 'C', ilo, ihi, H, tau, copy(CL)) ≈ Q' * CL
        @test P.ormhr!('R', 'N', ilo, ihi, H, tau, copy(CR)) ≈ CR * Q
        @test P.ormhr!('R', 'C', ilo, ihi, H, tau, copy(CR)) ≈ CR * Q'
        if T <: Real
            @test P.ormhr!('L', 'T', ilo, ihi, H, tau, copy(CL)) ≈ Q' * CL
            @test P.ormhr!('R', 'T', ilo, ihi, H, tau, copy(CR)) ≈ CR * Q'
        end
        @test H == H0                                  # the reflector store is read only
    end
end

@testitem "trexc moving a block up, trsen with a selection that is not leading" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(51)
    n = 9
    for T in (Float64, ComplexF64)
        A = randn(rng, T, n, n)
        S = schur(A)
        # move the last block to the front
        Tm = Matrix(S.T); Qm = Matrix(S.Z)
        last_ev = S.values[n]
        P.trexc!('V', Tm, Qm, n, 1)
        @test istriu(Tm, T <: Real ? -1 : 0)
        @test opnorm(Qm * Tm * Qm' - A, 1) <= 1.0e-11 * opnorm(A, 1) * n
        @test opnorm(Qm' * Qm - I, 1) <= 1.0e-12 * n
        first_ev = (T <: Real && !iszero(Tm[2, 1])) ? eigvals(Tm[1:2, 1:2]) : [complex(Tm[1, 1])]
        @test minimum(abs.(first_ev .- last_ev)) <= 1.0e-9 * opnorm(A, 1)
        # select the eigenvalues in the right half plane, wherever they sit
        sel = real.(S.values) .> 0
        m = count(sel)
        @test 0 < m < n
        for job in ('N', 'B')
            Ts = Matrix(S.T); Qs = Matrix(S.Z)
            _, _, w, s, sep = P.trsen!(job, 'V', sel, Ts, Qs)
            @test istriu(Ts, T <: Real ? -1 : 0)
            @test opnorm(Qs * Ts * Qs' - A, 1) <= 1.0e-10 * opnorm(A, 1) * n
            @test all(>(0), real.(w[1:m])) && all(<=(0), real.(w[(m + 1):n]))
            @test setdist(w, S.values) <= 1.0e-9 * opnorm(A, 1)
            if job === 'B'
                @test 0 < s <= 1 && sep > 0
            end
        end
    end
end

@testitem "trsyl with 2×2 blocks; a nearly singular 2×2 solve sets info" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(61)
    A = quasitri(rng, 7, (2, 5))
    B = quasitri(rng, 6, (1, 4))
    C = randn(rng, 7, 6)
    op(M, t) = t === 'N' ? M : transpose(M)
    for ta in ('N', 'T', 'C'), tb in ('N', 'T', 'C'), isgn in (1, -1)
        Bs = isgn == 1 ? B : B - 9I                                   # keep the spectra apart
        X, scale = P.trsyl!(ta, tb, isgn, A, Bs, copy(C))
        @test op(A, ta) * X + isgn * X * op(Bs, tb) ≈ scale * C rtol = 1.0e-9
        @test iszero(P._trsyl_info!(ta, tb, isgn, A, Bs, copy(C))[3])
    end
    # (A − λI)x = c with A − λI below the perturbation threshold: dlaln2 perturbs and reports it.
    @test P._syl_dlaln2(false, 1.0e-10, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)[4] == 1
    @test iszero(P._syl_dlaln2(false, 1.0e-10, 2.0, 1.0, -1.0, 2.0, 1.0, 1.0, 0.5)[4])
    A2 = [1.0 1.0e-200; -1.0e-200 1.0]; B1 = fill(1.0, 1, 1)
    @test P._trsyl_info!('N', 'N', -1, A2, B1, ones(2, 1))[3] == 1
    @test P._trsyl_info!('N', 'N', -1, B1, A2, ones(1, 2))[3] == 1
end

@testitem "gees: 2×2 blocks that lost an off-diagonal entry to underflow are made triangular" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    # Block 2:3 has a zero subdiagonal entry, block 4:5 a zero superdiagonal entry; block 6:7 is intact.
    T0 = [
        1.0 2.0 3.0 4.0 5.0 6.0 7.0
        0.0 2.0 9.0 1.0 2.0 3.0 4.0
        0.0 0.0 2.0 5.0 6.0 7.0 8.0
        0.0 0.0 0.0 3.0 0.0 1.0 2.0
        0.0 0.0 0.0 4.0 3.0 3.0 4.0
        0.0 0.0 0.0 0.0 0.0 5.0 2.0
        0.0 0.0 0.0 0.0 0.0 -2.0 5.0
    ]
    n = 7
    w0 = ComplexF64[1, 2 + 1im, 2 - 1im, 3 + 1im, 3 - 1im, 5 + 2im, 5 - 2im]
    Z0 = Matrix(qr(reshape(sin.(1.0:(n * n)), n, n)).Q)
    A0 = Z0 * T0 * Z0'
    T = copy(T0); Z = copy(Z0); w = copy(w0)
    P._gees_fix_underflow!(T, w, Z, true)
    @test istriu(view(T, 1:5, 1:5))
    @test T[7, 6] == -2.0
    @test w == ComplexF64[1, 2, 2, 3, 3, 5 + 2im, 5 - 2im]
    @test Z * T * Z' ≈ A0
    @test T[4, 5] == 4.0 && iszero(T[5, 4])
    # Without vectors the Schur form gets the same fix and Z is left alone.
    T2 = copy(T0); Z = copy(Z0); w = copy(w0)
    P._gees_fix_underflow!(T2, w, Z, false)
    @test Z == Z0 && T2 == T
end

@testitem "geev on dual numbers: a negligible subdiagonal still carries its derivative" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    using ForwardDiff: Dual, value, partials
    P = PureBLAS
    for np in (1, 3)
        seed = ntuple(i -> Float64(i), np)
        sv = collect(seed)
        d(v, s = 0.0) = Dual{Nothing}(v, (s .* seed)...)
        pv(x) = collect(partials(x).values)
        # [1 1; t 2] at t = 1e-300: λ = (3 ∓ √(1 + 4t))/2, so dλ/dt = ∓1.
        A = [d(1.0) d(1.0); d(1.0e-300, 1.0) d(2.0)]
        wr, wi, _, _ = P.geev!('N', 'N', copy(A))
        q = sortperm(value.(wr))
        @test value.(wr[q]) ≈ [1.0, 2.0]
        @test pv(wr[q[1]]) ≈ -sv
        @test pv(wr[q[2]]) ≈ sv
        @test all(iszero ∘ value, wi)
        # [1 t; t 2] at t = 0: λ = (3 ∓ √(1 + 4t²))/2, so dλ/dt = 0, and nothing is NaN.
        A = [d(1.0) d(0.0, 1.0); d(0.0, 1.0) d(2.0)]
        wr, wi, _, _ = P.geev!('N', 'N', copy(A))
        q = sortperm(value.(wr))
        @test value.(wr[q]) ≈ [1.0, 2.0]
        @test all(x -> all(y -> abs(y) <= 1.0e-12, pv(x)), wr)
        # The first matrix through gees: the diagonal of the Schur form carries the same derivatives.
        A = [d(1.0) d(1.0); d(1.0e-300, 1.0) d(2.0)]
        T, _, _ = P.gees!('N', copy(A))
        dg = [T[1, 1], T[2, 2]]; q = sortperm(value.(dg))
        @test pv(dg[q[1]]) ≈ -sv && pv(dg[q[2]]) ≈ sv
        # A triangular matrix whose strict upper part is zero in value and nonzero in its partials.
        A = [d(1.0, 1.0) d(0.0, 1.0) d(0.0, 2.0); d(0.0) d(2.0, -1.0) d(0.0, 1.0); d(0.0) d(0.0) d(4.0, 0.5)]
        wr, _, _, _ = P.geev!('N', 'N', copy(A))
        q = sortperm(value.(wr))
        @test value.(wr[q]) ≈ [1.0, 2.0, 4.0]
        @test pv(wr[q[1]]) ≈ sv && pv(wr[q[2]]) ≈ -sv && pv(wr[q[3]]) ≈ 0.5 .* sv
    end
end

@testmodule EdgeGeevDual begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    using ForwardDiff: Dual, value, partials
    export dualcheck

    # geev on A0 + Σ t_k·Es[k] against first-order perturbation theory: dλ_i/dt_k = (V⁻¹ E_k V)_ii for
    # simple eigenvalues.
    function dualcheck(A0, Es, tol)
        n = size(A0, 1)
        A = [Dual{Nothing}(A0[i, j], ntuple(k -> Es[k][i, j], length(Es))...) for i in 1:n, j in 1:n]
        # The number of partials is a run-time value here, so the type of `A` is unknown to inference. Behind
        # the barrier only the type that arrives is compiled; without it the caller infers `geev!` for all.
        wr, wi, _, _ = Base.inferencebarrier(PureBLAS.geev!)('N', 'N', A)
        F = eigen(A0)
        lam = complex.(value.(wr), value.(wi))
        ok = maximum(x -> minimum(y -> abs(x - y), F.values), lam) <= 1.0e-8 * opnorm(A0, 1)
        for (k, E) in enumerate(Es)
            dref = diag(F.vectors \ (E * F.vectors))
            for i in 1:n
                j = argmin(abs.(F.values .- lam[i]))
                dl = complex(partials(wr[i], k), partials(wi[i], k))
                ok &= isapprox(dl, dref[j]; atol = tol * (1 + maximum(abs, dref)))
            end
        end
        return ok
    end
end

@testitem "geev on dual numbers: derivatives match first-order perturbation theory" setup = [EdgeGeevDual] begin
    using LinearAlgebra, Random
    rng = MersenneTwister(71)
    for np in (1, 3), n in (2, 3, 6, 12)
        A0 = randn(rng, n, n)
        Es = [randn(rng, n, n) for _ in 1:np]
        @test dualcheck(A0, Es, 1.0e-7)
        # A Hessenberg matrix: zero in value below the subdiagonal, with nonzero partials there.
        @test dualcheck(triu(A0, -1), Es, 1.0e-7)
    end
end

@testitem "geev on dual numbers: zero values below the subdiagonal with live partials" setup = [EdgeGeevDual] begin
    using PureBLAS, LinearAlgebra, Random, ForwardDiff
    using ForwardDiff: Dual, value, partials
    rng = MersenneTwister(73)
    # Matrices that are block triangular in value, with simple eigenvalues, perturbed by dense partials:
    # the Hessenberg reduction of such a matrix meets columns that are zero in value only.
    function cases(n)
        d = collect(1.0:n) .+ 0.25 .* rand(rng, n)                 # distinct, well separated
        U = triu(randn(rng, n, n), 1) ./ n                         # small, so the eigenvectors stay well conditioned
        h = n ÷ 2
        blk = zeros(n, n)
        blk[1:h, 1:h] .= 0.3 .* randn(rng, h, h) + Diagonal(d[1:h])
        blk[(h + 1):n, (h + 1):n] .= 0.3 .* randn(rng, n - h, n - h) - Diagonal(d[(h + 1):n])
        cyc = zeros(n, n)                                          # one n-cycle: eigenvalues are the roots of unity
        p = randperm(rng, n)
        for k in 1:n
            cyc[p[mod1(k + 1, n)], p[k]] = 1.0
        end
        return (Matrix(Diagonal(d)), Diagonal(d) + U, Matrix(transpose(Diagonal(d) + U)), blk, cyc)
    end
    for np in (1, 3), n in (3, 5, 20), A0 in cases(n)
        @test dualcheck(A0, [randn(rng, n, n) for _ in 1:np], 1.0e-7)
    end
    big = cases(202)                    # diagonal, triangular, transposed triangular, block diagonal, cycle
    for A0 in (big[1], big[2], big[5])
        @test dualcheck(A0, [randn(rng, 202, 202)], 1.0e-5)
    end
    @test dualcheck(big[4], [randn(rng, 202, 202) for _ in 1:3], 1.0e-5)
    # The Schur form of such a matrix: T, Z and the eigenvalues satisfy A = Z·T·Zᵀ in value and partials.
    n = 20
    A0 = cases(n)[2]; E = randn(rng, n, n)
    A = Dual{Nothing}.(A0, E)
    T, Z, _ = PureBLAS.gees!('V', copy(A))
    Rm = Z * T * transpose(Z) - A
    @test maximum(abs ∘ value, Rm) <= 1.0e-10 * opnorm(A0, 1)
    @test maximum(x -> abs(partials(x, 1)), Rm) <= 1.0e-9 * (opnorm(E, 1) + opnorm(A0, 1))
    Om = transpose(Z) * Z - I
    @test maximum(abs ∘ value, Om) <= 1.0e-12 && maximum(x -> abs(partials(x, 1)), Om) <= 1.0e-10
    @test all(iszero, tril(T, -2))
    # Called directly, gehrd! has no differentiable result for such a matrix and says so.
    @test_throws "Hessenberg form has no derivative" PureBLAS.gehrd!(Dual{Nothing}.(Matrix(Diagonal(1.0:4)), randn(rng, 4, 4)))
end

@testitem "geev on dual numbers above the multishift threshold" setup = [EdgeGeevDual] begin
    using LinearAlgebra, Random
    rng = MersenneTwister(72)
    n = 202
    @test dualcheck(randn(rng, n, n), [randn(rng, n, n)], 1.0e-5)
end

@testitem "geev/gees on dual numbers: normal matrices, eigenvectors, repeated eigenvalues, nested duals" setup = [EdgeGeevDual] begin
    using PureBLAS, LinearAlgebra, Random, ForwardDiff
    using ForwardDiff: Dual, value, partials
    rng = MersenneTwister(74)
    pmax(M) = maximum(x -> maximum(abs, partials(x).values), M)
    vmax(M) = maximum(abs ∘ value, M)
    # Normal matrices, whose QR iteration converges in value long before it converges in the partials.
    n = 202
    cyc = zeros(n, n)
    p = randperm(rng, n)
    for k in 1:n
        cyc[p[mod1(k + 1, n)], p[k]] = 1.0
    end
    S = randn(rng, n, n); S = S + transpose(S)
    for A0 in (cyc, S)
        @test dualcheck(A0, [randn(rng, n, n) for _ in 1:3], 1.0e-9)
        # Schur form and vectors: A = Z·T·Zᵀ and ZᵀZ = I in value and in the partials.
        E = randn(rng, n, n)
        A = Dual{Nothing}.(A0, E)
        T, Z, _ = PureBLAS.gees!('V', copy(A))
        Rm = Z * T * transpose(Z) - A
        Om = transpose(Z) * Z - I
        @test vmax(Rm) <= 1.0e-11 * opnorm(A0, 1) && pmax(Rm) <= 1.0e-11 * opnorm(E, 1)
        @test vmax(Om) <= 1.0e-12 && pmax(Om) <= 1.0e-10
        @test all(iszero, tril(T, -2)) && iszero(pmax(tril(T, -2)))
    end
    # hseqr! called directly on a dual Hessenberg matrix with orthogonal values: compz = 'I' and 'V'.
    Fh = hessenberg(cyc)
    Q0 = Matrix(Fh.Q); H0 = triu(Matrix(Fh.H), -1)
    H = Dual{Nothing}.(H0, triu(randn(rng, n, n), -1))
    Hc = copy(H); Zi = zeros(eltype(H), n, n); w = zeros(Complex{eltype(H)}, n)
    @test iszero(PureBLAS.hseqr!('S', 'I', Hc, 1, n, w, Zi))
    Rm = Zi * Hc * transpose(Zi) - H
    @test vmax(Rm) <= 1.0e-11 && pmax(Rm) <= 1.0e-10
    @test all(iszero, tril(Hc, -2)) && iszero(pmax(tril(Hc, -2)))
    Hc = copy(H); Zv = Dual{Nothing}.(Q0, zeros(n, n)); w2 = zeros(Complex{eltype(H)}, n)
    @test iszero(PureBLAS.hseqr!('S', 'V', Hc, 1, n, w2, Zv))
    Rm = Zv * Hc * transpose(Zv) - Q0 * H * transpose(Q0)
    @test vmax(Rm) <= 1.0e-11 && pmax(Rm) <= 1.0e-10
    Hc = copy(H); w3 = zeros(Complex{eltype(H)}, n)
    @test iszero(PureBLAS.hseqr!('E', 'N', Hc, 1, n, w3, zeros(eltype(H), n, 0)))
    @test w3 == w
    @test partials(sum(real, w), 1) ≈ sum(i -> partials(H[i, i], 1), 1:n)
    # Eigenvectors: A·v = λ·v in value and partials, complex pairs included (columns j, j+1 = Re, Im).
    for A0 in (randn(rng, 20, 20), [0.0 0.0 1.0; 1.0 0.0 0.0; 0.0 1.0 0.0])
        m = size(A0, 1)
        A = Dual{Nothing}.(A0, randn(rng, m, m))
        wr, wi, _, VR = PureBLAS.geev!('N', 'V', copy(A))
        @test any(!iszero ∘ value, wi)
        j = 1
        while j <= m
            if iszero(value(wi[j]))
                r = A * VR[:, j] - wr[j] * VR[:, j]
                j += 1
            else
                x = VR[:, j]; y = VR[:, j + 1]
                r = vcat(A * x - (wr[j] * x - wi[j] * y), A * y - (wi[j] * x + wr[j] * y))
                j += 2
            end
            @test vmax(r) <= 1.0e-12 * m && pmax(r) <= 1.0e-11 * m
        end
    end
    # A repeated eigenvalue has no derivative: positive info when the partials couple the two, and the
    # plain result when they do not.
    @test_throws LinearAlgebra.LAPACKException PureBLAS.geev!('N', 'N', Dual{Nothing}.(Matrix(1.0I, 3, 3), randn(rng, 3, 3)))
    wr, wi, _, _ = PureBLAS.geev!('N', 'N', Dual{Nothing}.(Matrix(1.0I, 3, 3), zeros(3, 3)))
    @test all(x -> value(x) == 1 && iszero(partials(x, 1)), wr) && all(iszero ∘ value, wi)
    # `dual` returns a type that inference does not know; see `dualcheck`.
    geev, gees, trsen = Base.inferencebarrier.((PureBLAS.geev!, PureBLAS.gees!, PureBLAS.trsen!))
    for np in (1, 3)
        dual(A0, Es) = [Dual{Nothing}(A0[i, j], ntuple(k -> Es[k][i, j], np)...) for i in axes(A0, 1), j in axes(A0, 2)]
        pv(x) = collect(partials(x).values)
        # A dense matrix with the semisimple eigenvalue 2 twice. Partials c·I do not couple the two
        # (in exact arithmetic), so every eigenvalue has the derivative c; a dense partial does.
        Qo = Matrix(qr(randn(rng, 3, 3)).Q)
        A0 = Qo * Diagonal([1.0, 2.0, 2.0]) * transpose(Qo)
        cs = collect(1.0:np)
        wr, wi, _, _ = geev('N', 'N', dual(A0, [c * Matrix(1.0I, 3, 3) for c in cs]))
        @test sort(value.(wr)) ≈ [1.0, 2.0, 2.0] && all(iszero ∘ value, wi)
        @test all(x -> isapprox(pv(x), cs; atol = 1.0e-12), wr)
        T, Z, _ = gees('V', dual(A0, [c * Matrix(1.0I, 3, 3) for c in cs]))
        @test all(i -> isapprox(pv(T[i, i]), cs; atol = 1.0e-12), 1:3)
        @test_throws LinearAlgebra.LAPACKException geev('N', 'N', dual(A0, [randn(rng, 3, 3) for _ in 1:np]))
        @test_throws LinearAlgebra.LAPACKException gees('V', dual(A0, [randn(rng, 3, 3) for _ in 1:np]))
        # trsen! after gees!: the eigenvalues of a complex pair are (a + d)/2 ± i·wi with the partials of
        # the whole 2×2 block, and equal geev!'s.
        A0 = randn(rng, 8, 8)
        A = dual(A0, [randn(rng, 8, 8) for _ in 1:np])
        wr, wi, _, _ = geev('N', 'N', copy(A))
        @test any(!iszero ∘ value, wi)
        T, Z, _ = gees('V', copy(A))
        for sel in (falses(8), [isodd(i) for i in 1:8])
            _, _, w, _, _ = trsen('N', 'V', sel, copy(T), copy(Z))
            for x in w
                i = argmin(abs.(complex.(value.(wr), value.(wi)) .- complex(value(real(x)), value(imag(x)))))
                @test isapprox(pv(real(x)), pv(wr[i]); atol = 1.0e-9) && isapprox(pv(imag(x)), pv(wi[i]); atol = 1.0e-9)
            end
        end
    end
    # Nested dual numbers (second derivatives): Σλᵢ² = tr(A²), whose Hessian in (x₁, x₂) for
    # A = A0 + x₁E₁ + x₂E₂ is 2·tr(EᵢEⱼ).
    A0 = randn(rng, 6, 6); E1 = randn(rng, 6, 6); E2 = randn(rng, 6, 6)
    f(x) = begin
        wr, wi, _, _ = PureBLAS.geev!('N', 'N', A0 .+ x[1] .* E1 .+ x[2] .* E2)
        sum(abs2, wr) - sum(abs2, wi)
    end
    Hs = ForwardDiff.hessian(f, [0.0, 0.0])
    @test Hs ≈ 2 .* [tr(E1 * E1) tr(E1 * E2); tr(E2 * E1) tr(E2 * E2)] rtol = 1.0e-7
end

# A dual type of the public pair protocol (docs/src/dual.md) that is not ForwardDiff's.
@testmodule PairD2 begin
    import PureBLAS
    struct D2{V} <: Real
        v::V
        p::V
    end
    Base.convert(::Type{D2{V}}, x::D2{V}) where {V} = x
    Base.convert(::Type{D2{V}}, x::Real) where {V} = D2{V}(V(x), zero(V))
    D2{V}(x::Real) where {V} = D2{V}(V(x), zero(V))
    D2{V}(x::D2{V}) where {V} = x
    Base.promote_rule(::Type{D2{V}}, ::Type{S}) where {V, S <: Real} = D2{V}
    Base.:+(a::D2{V}, b::D2{V}) where {V} = D2{V}(a.v + b.v, a.p + b.p)
    Base.:-(a::D2{V}, b::D2{V}) where {V} = D2{V}(a.v - b.v, a.p - b.p)
    Base.:-(a::D2{V}) where {V} = D2{V}(-a.v, -a.p)
    Base.:*(a::D2{V}, b::D2{V}) where {V} = D2{V}(a.v * b.v, a.v * b.p + a.p * b.v)
    Base.:/(a::D2{V}, b::D2{V}) where {V} = D2{V}(a.v / b.v, (a.p - (a.v / b.v) * b.p) / b.v)
    Base.abs(a::D2) = signbit(a.v) ? -a : a
    Base.sqrt(a::D2{V}) where {V} = (s = sqrt(a.v); D2{V}(s, a.p / (2s)))
    Base.isless(a::D2, b::D2) = isless(a.v, b.v)
    Base.:<(a::D2, b::D2) = a.v < b.v
    Base.:<=(a::D2, b::D2) = a.v <= b.v
    Base.:(==)(a::D2, b::D2) = a.v == b.v && a.p == b.p
    Base.signbit(a::D2) = signbit(a.v)
    Base.copysign(a::D2, b::D2) = signbit(a) == signbit(b) ? a : -a
    Base.zero(::Type{D2{V}}) where {V} = D2{V}(zero(V), zero(V))
    Base.one(::Type{D2{V}}) where {V} = D2{V}(one(V), zero(V))
    Base.zero(::D2{V}) where {V} = zero(D2{V}); Base.one(::D2{V}) where {V} = one(D2{V})
    Base.eps(::Type{D2{V}}) where {V} = D2{V}(eps(V)); Base.floatmin(::Type{D2{V}}) where {V} = D2{V}(floatmin(V))
    Base.floatmax(::Type{D2{V}}) where {V} = D2{V}(floatmax(V))
    Base.isfinite(a::D2) = isfinite(a.v); Base.isnan(a::D2) = isnan(a.v); Base.iszero(a::D2) = iszero(a.v) && iszero(a.p)
    Base.muladd(a::D2, b::D2, c::D2) = a * b + c
    Base.hypot(a::D2, b::D2) = sqrt(a * a + b * b)
    Base.float(a::D2) = a
    Base.AbstractFloat(a::D2) = a
    PureBLAS.pair_eltype(::Type{D2{V}}) where {V <: Union{Float32, Float64}} = V
    PureBLAS.pair_parts(d::D2) = (d.v, d.p)
    PureBLAS.pair_make(::Type{D2{V}}, t::NTuple{2}) where {V} = D2{V}(t[1], t[2])
end

@testitem "geev on a pair type that is not ForwardDiff's: a coupled repeated eigenvalue is an error" setup = [PairD2] begin
    using PureBLAS, LinearAlgebra, Random, ForwardDiff
    using .PairD2: D2
    using LinearAlgebra: LAPACKException
    rng = MersenneTwister(41)
    E = randn(rng, 3, 3); A = randn(rng, 3, 3); I3 = Matrix(1.0I, 3, 3)
    @test_throws LAPACKException PureBLAS.geev!('N', 'N', D2{Float64}.(I3, E))
    @test_throws LAPACKException PureBLAS.geev!('N', 'N', ForwardDiff.Dual{Nothing}.(I3, E))
    r, i = PureBLAS.geev!('N', 'N', D2{Float64}.(A, E))[1:2]
    p = eigen(A); want = diag(p.vectors \ (E * p.vectors))
    for k in 1:3
        j = argmin(abs.(p.values .- complex(r[k].v, i[k].v)))
        @test complex(r[k].p, i[k].p) ≈ want[j] rtol = 1.0e-10
    end
end

@testitem "trevc! and tgevc!: the back-transform is Z times the eigenvectors of the triangular matrix" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, ForwardDiff, Random
    P = PureBLAS
    rng = MersenneTwister(71)
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    # The columns of 'B' and of Z·('A') differ by the normalization: one real factor for each
    # eigenvector. `pair` marks the first column of a complex pair, which shares its factor.
    function sameup(VB, W, pair, tol)
        j = 1; n = size(W, 2)
        while j <= n
            js = pair(j) ? (j:(j + 1)) : (j:j)
            w = vec(W[:, js]); b = vec(VB[:, js])
            k = argmax(abs.(w))
            isapprox(w .* (b[k] / w[k]), b; rtol = tol) || return false
            j = last(js) + 1
        end
        return true
    end
    for T in (Float32, Float64, ComplexF32, ComplexF64, D1), n in (1, 2, 3, 24, 67)
        blocks = T <: Real && n > 3 ? (2, 7, n - 1) : ()
        S = T <: Real ? T.(quasitri(rng, n, blocks)) : T.(triu(randn(rng, ComplexF64, n, n), 1) + Diagonal(1:n))
        Z = T.(randn(rng, T <: Real ? Float64 : ComplexF64, n, n))
        VA = zeros(T, n, n); VB = copy(Z); tol = T in (Float32, ComplexF32) ? 1.0e-3 : 1.0e-9
        P.trevc!('R', 'A', S, nothing, VA); P.trevc!('R', 'B', S, nothing, VB)
        @test sameup(VB, Z * VA, in(blocks), tol)
        T === D1 && continue
        # The pencil (S, I) has the eigenvectors of S.
        E = Matrix{T}(I, n, n); VA = zeros(T, n, n); VB = copy(Z)
        @test iszero(P.tgevc!('R', 'A', S, E, E, VA)) && iszero(P.tgevc!('R', 'B', S, E, E, VB))
        @test sameup(VB, Z * VA, in(blocks), tol)
    end
end

@testitem "trevc!: bit-identical at every thread count" tags = [:checks] setup = [EdgeGeev] begin
    using PureBLAS, Random
    const P = PureBLAS
    if Threads.nthreads() < 2
        @test_skip "needs >= 2 julia threads"
    else
        # The last back-transform reads an n × (n - 1) block, here about 1.5 times the threading floor.
        n = isqrt(3 * P._L1_MT_MIN ÷ (2 * sizeof(Float64)))
        rng = MersenneTwister(72)
        S = quasitri(rng, n, (2, 9, n - 1)) + 10.0n * [i == j for i in 1:n, j in 1:n]
        Z = randn(rng, n, n)
        old = P.get_num_threads()
        try
            P.set_num_threads(1)
            V1 = copy(Z); P.trevc!('R', 'B', S, nothing, V1)
            for nw in 2:Threads.nthreads()
                P.set_num_threads(nw)
                pool = P._gemm_pool(Float64); g0 = @atomic pool.gen
                V = copy(Z); P.trevc!('R', 'B', S, nothing, V)
                @test (@atomic pool.gen) != g0 || P._SME_F64        # the pool ran
                @test reinterpret(UInt64, V) == reinterpret(UInt64, V1)
            end
        finally
            P.set_num_threads(old)
        end
    end
end

@testitem "trsyl!: larger sizes with 2×2 blocks, and scale < 1 against overflow" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, ForwardDiff, Random
    P = PureBLAS
    rng = MersenneTwister(81)
    op(M, t) = t === 'N' ? M : t === 'T' ? transpose(M) : M'
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    for T in (Float32, Float64, ComplexF32, ComplexF64, D1), (m, n) in ((1, 40), (40, 1), (37, 50), (50, 37))
        real_ = T <: Real
        quasi(k) = k == 1 ? ones(1, 1) : quasitri(rng, k, (3, k - 1)) ./ k
        tri(k) = triu(randn(rng, ComplexF64, k, k), 1) ./ k + Diagonal((1:k) ./ k)
        A = T.(real_ ? quasi(m) : tri(m)); B = T.(real_ ? quasi(n) : tri(n))
        C = T.(real_ ? randn(rng, m, n) : randn(rng, ComplexF64, m, n))
        R = T === D1 ? Float64 : real(T)
        for ta in ('N', 'C'), tb in ('N', 'C')
            X, scale = P.trsyl!(ta, tb, 1, A, B, copy(C))
            @test isone(scale)
            @test op(A, ta) * X + X * op(B, tb) ≈ C rtol = 1.0e4 * eps(R)
            # Factors near the bottom of the range and C near the top: X alone would overflow.
            T === D1 && continue
            lo = R === Float32 ? 1.0f-20 : 1.0e-160; hi = R === Float32 ? 1.0f25 : 1.0e200
            As = A .* lo; Bs = B .* lo; Cs = C .* hi
            Xs, scale = P.trsyl!(ta, tb, 1, As, Bs, copy(Cs))
            @test 0 < scale < 1 && all(isfinite, Xs)
            @test op(As, ta) * Xs + Xs * op(Bs, tb) ≈ scale .* Cs rtol = 1.0e4 * eps(R)
        end
    end
end

@testitem "trsyl!: bit-identical at every thread count" tags = [:checks] setup = [EdgeGeev] begin
    using PureBLAS, Random
    const P = PureBLAS
    if Threads.nthreads() < 2
        @test_skip "needs >= 2 julia threads"
    else
        # The last column's update reads an n × (n - 1) block, here about 1.5 times the threading floor.
        n = isqrt(3 * P._L1_MT_MIN ÷ (2 * sizeof(Float64)))
        rng = MersenneTwister(82)
        A = quasitri(rng, n, (2, 9, n - 1)) ./ n; B = quasitri(rng, n, (1, 5)) ./ n
        C = randn(rng, n, n)
        old = P.get_num_threads()
        try
            for ta in ('N', 'T'), tb in ('N', 'T')
                P.set_num_threads(1)
                X1, _ = P.trsyl!(ta, tb, 1, A, B, copy(C))
                for nw in 2:Threads.nthreads()
                    P.set_num_threads(nw)
                    pool = P._gemm_pool(Float64); g0 = @atomic pool.gen
                    X, _ = P.trsyl!(ta, tb, 1, A, B, copy(C))
                    @test (@atomic pool.gen) != g0 || P._SME_F64     # the pool ran
                    @test reinterpret(UInt64, X) == reinterpret(UInt64, X1)
                end
            end
        finally
            P.set_num_threads(old)
        end
    end
end

@testitem "trevc!, tgevc! and trsyl!: 0 bytes at steady state" setup = [EdgeGeev] begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS          # const: a call through a global boxes the returned tuple
    rng = MersenneTwister(91)
    trevc_bytes(V, S) = @allocated P.trevc!('R', 'B', S, nothing, V)
    tgevc_bytes(V, S, E) = @allocated P.tgevc!('R', 'B', S, E, V, V)
    trsyl_bytes(ta, tb, A, B, C) = @allocated P.trsyl!(ta, tb, 1, A, B, C)
    old = P.get_num_threads()
    try
        for nt in unique((1, Threads.nthreads())), T in (Float32, Float64, ComplexF32, ComplexF64), n in (5, 40)
            P.set_num_threads(nt)
            S = T <: Real ? T.(quasitri(rng, n, (2,))) : T.(triu(randn(rng, ComplexF64, n, n), 1) + Diagonal(1:n))
            E = Matrix{T}(I, n, n); Z = randn(rng, T, n, n)
            for f in (() -> trevc_bytes(copy(Z), S), () -> tgevc_bytes(copy(Z), S, E))
                f()
                @test iszero(f())
            end
            for ta in ('N', 'C'), tb in ('N', 'C')
                trsyl_bytes(ta, tb, S, S, copy(Z))
                @test iszero(trsyl_bytes(ta, tb, S, S, copy(Z)))
            end
        end
    finally
        P.set_num_threads(old)
    end
end
