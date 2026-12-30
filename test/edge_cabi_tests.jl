# Edge cases of the C interface and of `activate()`: which symbols are routed, the uplo = 'U'
# tridiagonal reduction, status and output arguments, quick returns, and invalid arguments.
#
# Entries are called either through LinearAlgebra after `activate()` or directly, with every argument
# passed as a pointer into a one-element array, as a Fortran caller passes them.

@testitem "activate(): every BLAS/LAPACK symbol LinearAlgebra calls is registered or listed" begin
    using PureBLAS, LinearAlgebra
    src = joinpath(pkgdir(LinearAlgebra), "src")
    text = read(joinpath(src, "blas.jl"), String) * read(joinpath(src, "lapack.jl"), String)
    names = Set{String}()
    # Symbol literals in the wrappers' type loops (`:dgemm_`, `:cblas_ddot`) and direct `@blasfunc(name)`.
    for m in eachmatch(r":(cblas_[a-z0-9_]+|[a-z0-9]+_)\b", text)
        push!(names, m.captures[1])
    end
    for m in eachmatch(r"@blasfunc\(([a-z0-9_]+)\)", text)
        push!(names, m.captures[1])
    end
    # Keep the names libblastrampoline exports: that removes literals that are not BLAS/LAPACK symbols.
    called = intersect(names, Set(BLAS.get_config().exported_symbols))
    @test length(called) > 300
    registered = Set(first.(PureBLAS._LBT_REGISTRARS))
    listed = Set(PureBLAS._LBT_NOT_ROUTED)
    unrouted = sort!(collect(setdiff(called, registered, listed)))
    isempty(unrouted) || @info "called by LinearAlgebra, not registered and not in _LBT_NOT_ROUTED" unrouted
    @test isempty(unrouted)
    @test isempty(intersect(registered, listed))      # a listed symbol that got registered must leave the list
    @test issubset(listed, called)                    # and the list names only symbols LinearAlgebra calls
end

@testitem "activate(): dot and axpby run PureBLAS; deactivate() restores the previous state" begin
    using PureBLAS, LinearAlgebra
    fwd(name) = BLAS.lbt_get_forward(name, Int32(BLAS.LBT_INTERFACE_ILP64), Int32(BLAS.LBT_F2C_PLAIN))
    cnames = ("cblas_ddot", "cblas_sdot", "cblas_zdotc_sub", "cblas_cdotc_sub", "cblas_zdotu_sub", "cblas_cdotu_sub")
    before = map(fwd, cnames)
    libs_before = [l.libname for l in BLAS.get_config().loaded_libs]
    @test PureBLAS.deactivate() isa PureBLAS.RoutingStatus      # without activate(): nothing happens
    @test map(fwd, cnames) == before
    PureBLAS.activate()
    try
        @test PureBLAS.is_active()
        for name in cnames
            @test fwd(name) == PureBLAS._OUR_PTRS[name]
        end
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            x = T[1, 2, 3, 4, 5, 6, 7]; y = T[2, -1, 4, 0, 3, 1, -2]
            if T <: Complex
                x .+= im .* T[1, 0, 2, 1, 0, 3, 1]; y .-= im .* T[0, 2, 1, 1, 3, 0, 2]
                @test BLAS.dotu(x, y) ≈ sum(x .* y)
            end
            @test dot(x, y) ≈ sum(conj.(x) .* y)
            @test dot(view(x, 1:2:7), view(y, 7:-2:1)) ≈ sum(conj.(x[1:2:7]) .* y[7:-2:1])
            @test iszero(dot(T[], T[]))
            a = T(2); b = T(-3); y2 = copy(y)
            BLAS.axpby!(a, x, b, y2)
            @test y2 ≈ a .* x .+ b .* y
        end
    finally
        PureBLAS.deactivate()
    end
    @test !PureBLAS.is_active()
    @test map(fwd, cnames) == before
    @test [l.libname for l in BLAS.get_config().loaded_libs] == libs_before
end

@testitem "activate(): hessenberg of Symmetric and Hermitian, uplo U and L" begin
    using PureBLAS, LinearAlgebra, Random
    rng = MersenneTwister(3)
    PureBLAS.activate()
    try
        for T in (Float64, ComplexF64, Float32, ComplexF32), uplo in (:U, :L), n in (1, 2, 7, 40)
            M = randn(rng, T, n, n); S = M + M'
            A = T <: Real ? Symmetric(copy(S), uplo) : Hermitian(copy(S), uplo)
            F = hessenberg(A)
            Q = Matrix(F.Q); H = Matrix(F.H)
            tol = 100 * n * eps(real(T)) * max(1, opnorm(S, 1))
            @test norm(Q * H * Q' - S) <= tol
            @test norm(Q' * Q - I) <= 100 * n * eps(real(T))
            @test istril(H, 1) && istriu(H, -1)                 # tridiagonal
            # orgtr builds the same Q that ormtr applies, and ormtr works from both sides.
            @test LAPACK.orgtr!(F.Q.uplo, copy(F.Q.factors), copy(F.Q.τ)) ≈ Q
            X = randn(rng, T, 3, n); Y = randn(rng, T, n, 3)
            @test F.Q * Y ≈ Q * Y
            @test F.Q' * Y ≈ Q' * Y
            @test X * F.Q ≈ X * Q
            @test X * F.Q' ≈ X * Q'
        end
    finally
        PureBLAS.deactivate()
    end
end

@testitem "C interface: syevr leaves isuppz alone when jobz = 'N'" begin
    using PureBLAS, LinearAlgebra
    n = 5
    S = [Float64(min(i, j)) for i in 1:n, j in 1:n]
    for jz in ('N', 'V')
        A = copy(S); w = zeros(n); z = zeros(n, n); isuppz = fill(Int64(-77), 2n)
        work = zeros(26n); iwork = zeros(Int64, 10n)
        jobz = UInt8[jz]; range = UInt8['A']; uplo = UInt8['U']
        nn = Int64[n]; vl = [0.0]; vu = [0.0]; il = Int64[0]; iu = Int64[0]; abstol = [-1.0]
        m = Int64[0]; lwork = Int64[26n]; liwork = Int64[10n]; info = Int64[99]
        GC.@preserve A w z isuppz work iwork jobz range uplo nn vl vu il iu abstol m lwork liwork info begin
            PureBLAS.dsyevr_64_(
                pointer(jobz), pointer(range), pointer(uplo), pointer(nn), pointer(A), pointer(nn),
                pointer(vl), pointer(vu), pointer(il), pointer(iu), pointer(abstol), pointer(m), pointer(w),
                pointer(z), pointer(nn), pointer(isuppz), pointer(work), pointer(lwork), pointer(iwork),
                pointer(liwork), pointer(info), Clong(1), Clong(1), Clong(1)
            )
        end
        @test iszero(info[1])
        @test m[1] == n
        @test w ≈ eigvals(Symmetric(S))
        if jz == 'N'
            @test all(==(-77), isuppz)
        else
            @test isuppz[1:2] == [1, n]
        end
    end
end

@testitem "C interface: workspace query by liwork = -1 alone" begin
    using PureBLAS
    n = 4
    A = zeros(n, n); w = zeros(n); work = [-5.0]; iwork = Int64[-5]
    jobz = UInt8['V']; uplo = UInt8['L']; nn = Int64[n]; lwork = Int64[1]; liwork = Int64[-1]; info = Int64[99]
    GC.@preserve A w work iwork jobz uplo nn lwork liwork info begin
        PureBLAS.dsyevd_64_(
            pointer(jobz), pointer(uplo), pointer(nn), pointer(A), pointer(nn), pointer(w), pointer(work),
            pointer(lwork), pointer(iwork), pointer(liwork), pointer(info), Clong(1), Clong(1)
        )
    end
    @test iszero(info[1])
    @test work[1] >= 1 && iwork[1] >= 1
    @test iszero(A) && iszero(w)                             # a query computes nothing
end

@testitem "C interface: status reaches info (ggev, tgsen)" begin
    using PureBLAS, LinearAlgebra
    # A pencil of NaNs: the QZ iteration cannot converge, so info > 0 and VR is not written.
    n = 3
    A = fill(NaN, n, n); B = Matrix{Float64}(I, n, n)
    ar = zeros(n); ai = zeros(n); be = zeros(n); vl = zeros(1, 1); vr = fill(-7.0, n, n); work = zeros(8n)
    jl = UInt8['N']; jr = UInt8['V']; nn = Int64[n]; one1 = Int64[1]; lwork = Int64[8n]; info = Int64[0]
    GC.@preserve A B ar ai be vl vr work jl jr nn one1 lwork info begin
        PureBLAS.dggev3_64_(
            pointer(jl), pointer(jr), pointer(nn), pointer(A), pointer(nn), pointer(B), pointer(nn),
            pointer(ar), pointer(ai), pointer(be), pointer(vl), pointer(one1), pointer(vr), pointer(nn),
            pointer(work), pointer(lwork), pointer(info), Clong(1), Clong(1)
        )
    end
    @test 1 <= info[1] <= n + 1
    @test all(==(-7.0), vr)

    # tgsen: m is the size of the selected cluster and info is 0 for a clean reordering.
    S = [1.0 2.0; 0.0 3.0]; T = [1.0 0.5; 0.0 2.0]; Q = Matrix{Float64}(I, 2, 2); Z = Matrix{Float64}(I, 2, 2)
    S0 = copy(S); T0 = copy(T)
    sel = Int64[0, 1]; ar = zeros(2); ai = zeros(2); be = zeros(2); work = zeros(64); iwork = zeros(Int64, 64)
    ijob = Int64[0]; want = Int64[1]; nn = Int64[2]; m = Int64[-1]; lwork = Int64[64]; liwork = Int64[64]
    info = Int64[99]
    tgsen() = GC.@preserve S T Q Z sel ar ai be work iwork ijob want nn m lwork liwork info begin
        PureBLAS.dtgsen_64_(
            pointer(ijob), pointer(want), pointer(want), pointer(sel), pointer(nn), pointer(S), pointer(nn),
            pointer(T), pointer(nn), pointer(ar), pointer(ai), pointer(be), pointer(Q), pointer(nn),
            pointer(Z), pointer(nn), pointer(m), C_NULL, C_NULL, C_NULL, pointer(work), pointer(lwork),
            pointer(iwork), pointer(liwork), pointer(info)
        )
    end
    tgsen()
    @test iszero(info[1])
    @test m[1] == 1
    @test ar[1] / be[1] ≈ 1.5                                # the selected eigenvalue 3/2 now leads
    @test Q * S * Z' ≈ S0 && Q * T * Z' ≈ T0
    # ijob ≠ 0 (condition estimates) is not implemented: reported as an invalid first argument.
    ijob[1] = 1; info[1] = 99
    tgsen()
    @test info[1] == -1
end

@testitem "C interface: gemv/gbmv with an empty dimension do not touch y; scal with incx ≤ 0 is a no-op" begin
    using PureBLAS
    for (m, n) in ((0, 3), (3, 0))
        A = zeros(max(m, 1), max(n, 1)); x = ones(3); y = [1.0, 2.0, 3.0]; y0 = copy(y)
        tr = UInt8['N']; mm = Int64[m]; nn = Int64[n]; ld = Int64[max(m, 1)]; inc = Int64[1]
        al = [2.0]; be = [5.0]; k0 = Int64[0]
        GC.@preserve A x y tr mm nn ld inc al be k0 begin
            PureBLAS.dgemv_64_(
                pointer(tr), pointer(mm), pointer(nn), pointer(al), pointer(A), pointer(ld), pointer(x),
                pointer(inc), pointer(be), pointer(y), pointer(inc), Clong(1)
            )
            @test y == y0
            PureBLAS.dgbmv_64_(
                pointer(tr), pointer(mm), pointer(nn), pointer(k0), pointer(k0), pointer(al), pointer(A),
                pointer(ld), pointer(x), pointer(inc), pointer(be), pointer(y), pointer(inc), Clong(1)
            )
            @test y == y0
        end
    end
    for ix in (0, -1)
        x = [1.0, 2.0, 3.0]; nn = Int64[3]; a = [4.0]; inc = Int64[ix]
        GC.@preserve x nn a inc PureBLAS.dscal_64_(pointer(nn), pointer(a), pointer(x), pointer(inc))
        @test x == [1.0, 2.0, 3.0]
    end
end

@testitem "C interface: invalid arguments set info < 0 or return; no exception leaves an entry" begin
    using PureBLAS, LinearAlgebra
    n = 3
    A = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]; B = ones(n, 1); ipiv = Int64[1, 2, 3]
    nn = Int64[n]; one1 = Int64[1]; info = Int64[99]
    # getrs: an invalid trans letter is argument 1.
    tr = UInt8['X']
    GC.@preserve A B ipiv nn one1 info tr begin
        PureBLAS.dgetrs_64_(
            pointer(tr), pointer(nn), pointer(one1), pointer(A), pointer(nn), pointer(ipiv), pointer(B),
            pointer(nn), pointer(info), Clong(1)
        )
    end
    @test info[1] == -1
    @test B == ones(n, 1)
    # potrf: an invalid uplo is argument 1; lowercase is the same letter.
    ch = cholesky(Symmetric(A))
    for ul in ('X', 'l', 'u')
        C = copy(A); u = UInt8[ul]; info[1] = 99
        GC.@preserve C u nn info PureBLAS.dpotrf_64_(pointer(u), pointer(nn), pointer(C), pointer(nn), pointer(info), Clong(1))
        if ul == 'X'
            @test info[1] == -1
            @test C == A
        else
            @test iszero(info[1])
            @test (ul == 'l' ? LowerTriangular(C) ≈ ch.L : UpperTriangular(C) ≈ ch.U)
        end
    end
    # sytrd: uplo is argument 1, n is argument 2.
    d = zeros(n); e = zeros(n - 1); tau = zeros(n - 1); work = zeros(64); lwork = Int64[64]
    for (ul, nv, want) in (('X', n, -1), ('U', -1, -2))
        C = copy(A); u = UInt8[ul]; nbad = Int64[nv]; info[1] = 99
        GC.@preserve C u nbad nn d e tau work lwork info begin
            PureBLAS.dsytrd_64_(
                pointer(u), pointer(nbad), pointer(C), pointer(nn), pointer(d), pointer(e), pointer(tau),
                pointer(work), pointer(lwork), pointer(info), Clong(1)
            )
        end
        @test info[1] == want
        @test C == A
    end
    # gemv: an invalid trans letter returns without touching y (the reference calls xerbla).
    x = ones(n); y = [1.0, 2.0, 3.0]; al = [1.0]; be = [0.5]
    GC.@preserve A x y tr nn one1 al be begin
        PureBLAS.dgemv_64_(
            pointer(tr), pointer(nn), pointer(nn), pointer(al), pointer(A), pointer(nn), pointer(x),
            pointer(one1), pointer(be), pointer(y), pointer(one1), Clong(1)
        )
    end
    @test y == [1.0, 2.0, 3.0]
end

@testitem "activate(): gesdd with jobz = 'O'" begin
    using PureBLAS, LinearAlgebra, Random
    rng = MersenneTwister(8)
    PureBLAS.activate()
    try
        for T in (Float64, ComplexF64, Float32), (m, n) in ((6, 4), (4, 6), (5, 5))
            A = randn(rng, T, m, n)
            U, S, VT = LAPACK.gesdd!('O', copy(A))
            @test S ≈ svdvals(A)
            @test U * Diagonal(S) * VT ≈ A
        end
    finally
        PureBLAS.deactivate()
    end
end

@testitem "native LAPACK entries read option letters in either case" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(5)
    n = 6
    M = randn(rng, n, n); S = M * M' + n * I
    L = copy(S); P.potrf!(L; uplo = 'L')
    l = copy(S); P.potrf!(l; uplo = 'l')
    @test l == L
    @test_throws ArgumentError P.potrf!(copy(S); uplo = 'X')
    B = randn(rng, n, 2)
    X1 = copy(B); P.potrs!(L, X1; uplo = 'l')
    X2 = copy(B); P.potrs!(L, X2; uplo = 'L')
    @test X1 == X2
    X1 = copy(B); P.trtrs!(L, X1; uplo = 'l', trans = 't', diag = 'n')
    X2 = copy(B); P.trtrs!(L, X2; uplo = 'L', trans = 'T', diag = 'N')
    @test X1 == X2
    @test P.trcon!(L; uplo = 'l', diag = 'n') == P.trcon!(L; uplo = 'L', diag = 'N')
    X1 = copy(L); P.trtri!(X1; uplo = 'l')
    X2 = copy(L); P.trtri!(X2; uplo = 'L')
    @test X1 == X2
    A = randn(rng, n, n); tau = zeros(n); P.geqrf!(A, tau)
    C = randn(rng, n, 3)
    X1 = copy(C); P.ormqr!('l', 't', A, tau, X1)
    X2 = copy(C); P.ormqr!('L', 'T', A, tau, X2)
    @test X1 == X2
    @test_throws ArgumentError P.ormqr!('X', 'N', A, tau, copy(C))
end
