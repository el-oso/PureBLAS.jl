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

    # Every LAPACK entry with an `info` argument, called twice with arguments built from its own
    # signature: once with every size -1, once with every size 3 and every leading dimension 1. The
    # call must return, and `info` must be the negative position of the first invalid argument.
    letter = Dict(
        :uplo => 'U', :side => 'L', :diag => 'N', :range => 'A', :order => 'B', :norm => '1', :normtype => '1',
        :way => 'C', :fact => 'N', :howmny => 'A',
    )                                                   # every other option letter is 'N'
    letter_of(fname, arg) = arg === :job && occursin("hseqr", fname) ? 'E' :
        arg === :side && occursin("trevc", fname) ? 'R' : get(letter, arg, 'N')
    isworklen(arg) = arg in (:lwork, :lrwork, :liwork)
    notasize = (:select, :isgn, :wantq, :wantz)         # integer arguments that -1 does not make invalid
    # With sizes 3 and leading dimensions 1, the entries whose first invalid argument is not their
    # first leading dimension. `nothing`: the call is valid (the leading dimension is not referenced
    # for the option letter 'N') and runs.
    small_ld = Dict(
        "stev" => nothing, "stegr" => nothing, "bdsdc" => nothing,
        "sbdsqr" => -5, "dbdsqr" => -5,                 # ncc ≠ 0 is not implemented in the real routine
        "tgsen" => -1,                                  # ijob ≠ 0 is not implemented
    )
    function run_entry(f, argnames, argtypes, sizeval, ldval)
        keep = Any[]; args = Any[]; info = Int64[7]
        fname = string(nameof(f))
        for (a, P) in zip(argnames, argtypes)
            if P === Clong
                push!(args, Clong(1)); continue
            elseif P === Ptr{Cvoid}
                push!(args, C_NULL); continue
            end
            E = eltype(P)
            buf = if a === :info
                info
            elseif E === UInt8
                UInt8[letter_of(fname, a)]
            elseif E === Int64
                fill(Int64(isworklen(a) ? 4096 : a === :isgn ? 1 : startswith(string(a), "ld") ? ldval : sizeval), 4096)
            else
                zeros(E, 4096)
            end
            push!(keep, buf); push!(args, pointer(buf))
        end
        threw = false
        GC.@preserve keep try
            f(args...)
        catch
            threw = true
        end
        return threw, info[1]
    end
    function survey()
        wrong = String[]; ncalled = 0
        for name in names(PureBLAS; all = true)
            fname = string(name)
            endswith(fname, "_64_") || continue
            f = getfield(PureBLAS, name)
            f isa Function || continue
            m = only(methods(f))
            argnames = Base.method_argnames(m)[2:end]
            argtypes = collect(m.sig.parameters)[2:end]
            :info in argnames || continue
            ncalled += 1
            isint(i) = argtypes[i] === Ptr{Int64} && argnames[i] !== :info && !isworklen(argnames[i])
            # Every size -1.
            firstsize = findfirst(i -> isint(i) && !(argnames[i] in notasize), eachindex(argnames))
            threw, inf = run_entry(f, argnames, argtypes, -1, -1)
            (!threw && inf == -firstsize) || push!(wrong, "$fname sizes -1: threw = $threw, info = $inf, expected $(-firstsize)")
            # Every size 3, every leading dimension 1.
            firstld = findfirst(i -> isint(i) && startswith(string(argnames[i]), "ld"), eachindex(argnames))
            key = findfirst(k -> occursin(k, fname), collect(keys(small_ld)))
            want = !isnothing(key) ? small_ld[collect(keys(small_ld))[key]] : isnothing(firstld) ? nothing : -firstld
            threw, inf = run_entry(f, argnames, argtypes, 3, 1)
            ok = !threw && (isnothing(want) ? inf >= 0 : inf == want)
            ok || push!(wrong, "$fname sizes 3, ld 1: threw = $threw, info = $inf, expected $(isnothing(want) ? "≥ 0" : want)")
        end
        return wrong, ncalled
    end
    wrong, ncalled = survey()
    foreach(println, wrong)                             # each line names the entry and what it returned
    @test isempty(wrong)
    @test ncalled > 250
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

@testitem "C interface: axpby in one pass (x and y the same vector, overlap, zero scalars)" begin
    using PureBLAS, LinearAlgebra
    # Arguments as a Fortran caller passes them: scalars by reference, `xo`/`yo` element offsets into
    # one buffer so that x and y can be the same memory or overlap.
    function axpby!(f, buf::Vector{T}, n, a, xo, ix, b, yo, iy) where {T}
        nn = Int64[n]; av = T[a]; bv = T[b]; ixv = Int64[ix]; iyv = Int64[iy]
        GC.@preserve buf nn av bv ixv iyv f(
            pointer(nn), pointer(av), pointer(buf, xo + 1), pointer(ixv), pointer(bv), pointer(buf, yo + 1),
            pointer(iyv)
        )
        return buf
    end
    # The element-by-element definition, in the order a scalar loop runs.
    function ref!(buf::Vector{T}, n, a, xo, ix, b, yo, iy) where {T}
        kx = ix > 0 ? 1 : 1 + (1 - n) * ix; ky = iy > 0 ? 1 : 1 + (1 - n) * iy
        for _ in 1:n
            buf[yo + ky] = a * buf[xo + kx] + b * buf[yo + ky]; kx += ix; ky += iy
        end
        return buf
    end
    for (T, f) in (
            (Float32, PureBLAS.saxpby_64_), (Float64, PureBLAS.daxpby_64_),
            (ComplexF32, PureBLAS.caxpby_64_), (ComplexF64, PureBLAS.zaxpby_64_),
        )
        a = T <: Complex ? T(2, 1) : T(2); b = T <: Complex ? T(-3, 2) : T(3)
        x0 = T[T <: Complex ? T(i, -i / 2) : T(i) for i in 1:90]
        # x and y the same vector: y[i] = (a + b)·x[i]. n = 37 covers a vector body and a remainder.
        for (n, inc) in ((37, 1), (1, 1), (20, 2), (37, -1), (20, -2))
            got = axpby!(f, copy(x0), n, a, 0, inc, b, 0, inc)
            @test got ≈ ref!(copy(x0), n, a, 0, inc, b, 0, inc)
            @test got[1] ≈ (a + b) * x0[1]
        end
        # y starts one element after x: every step reads the element the step before wrote.
        for n in (3, 40)
            @test axpby!(f, copy(x0), n, a, 0, 1, b, 1, 1) ≈ ref!(copy(x0), n, a, 0, 1, b, 1, 1)
            @test axpby!(f, copy(x0), n, a, 1, 1, b, 0, 1) ≈ ref!(copy(x0), n, a, 1, 1, b, 0, 1)
        end
        # Distinct vectors, mixed and negative increments.
        for (ix, iy) in ((1, 1), (-1, 2), (2, -1), (-1, -1))
            @test axpby!(f, copy(x0), 20, a, 0, ix, b, 45, iy) ≈ ref!(copy(x0), 20, a, 0, ix, b, 45, iy)
        end
        # beta = 0: y is not read, so a NaN in it does not reach the result.
        buf = copy(x0); buf[46:65] .= T(NaN)
        @test axpby!(f, buf, 20, a, 0, 1, zero(T), 45, 1)[46:65] == a .* x0[1:20]
        # alpha = 0: x is not read, so an Inf in it does not reach the result.
        buf = copy(x0); buf[1:20] .= T(Inf)
        @test axpby!(f, buf, 20, zero(T), 0, 1, b, 45, 1)[46:65] ≈ b .* x0[46:65]
        buf = copy(x0); buf[1:20] .= T(Inf)
        @test axpby!(f, buf, 20, zero(T), 0, 1, b, 45, -2)[46:2:84] ≈ b .* x0[46:2:84]
        # Both zero: y is set to zero.
        buf = copy(x0); buf[1:20] .= T(NaN); buf[46:65] .= T(NaN)
        @test all(iszero, axpby!(f, buf, 20, zero(T), 0, 1, zero(T), 45, 1)[46:65])
        # n ≤ 0 and incy = 0 change nothing.
        @test axpby!(f, copy(x0), 0, a, 0, 1, b, 45, 1) == x0
        @test axpby!(f, copy(x0), 5, a, 0, 1, b, 45, 0) == x0
    end
    PureBLAS.activate()
    try
        x = [1.0, 2.0]
        @test BLAS.axpby!(2.0, x, 3.0, x) == [5.0, 10.0]
    finally
        PureBLAS.deactivate()
    end
end

@testitem "C interface: argument numbers of gesdd, trexc, trsen, stein" begin
    using PureBLAS, LinearAlgebra
    # Call an entry with Fortran-style arguments: a Char or an Int goes by reference, an array as its
    # pointer, `nothing` stands for a hidden string length. Returns `info`.
    function lap(f, args...)
        boxes = Any[a isa Char ? UInt8[a] : a isa Int ? Int64[a] : a for a in args]
        info = Int64[77]
        ptrs = Any[b isa Array ? pointer(b) : Clong(1) for b in boxes]
        hid = findfirst(isnothing, boxes)
        at = isnothing(hid) ? length(ptrs) + 1 : hid
        insert!(ptrs, at, pointer(info))
        GC.@preserve boxes info f(ptrs...)
        return info[1]
    end
    n = 4
    for (T, f) in (
            (Float32, PureBLAS.sgesdd_64_), (Float64, PureBLAS.dgesdd_64_),
            (ComplexF32, PureBLAS.cgesdd_64_), (ComplexF64, PureBLAS.zgesdd_64_),
        )
        R = real(T)
        A = T[i + 2j + (i == j) for i in 1:n, j in 1:n]; s = zeros(R, n); U = zeros(T, n, n); Vt = zeros(T, n, n)
        work = zeros(T, 64); rwork = zeros(R, 512); iwork = zeros(Int64, 64)
        # (jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, [rwork,] iwork, info)
        call(jz, m, nc, lda, ldu, ldvt) = T <: Complex ?
            lap(f, jz, m, nc, copy(A), lda, s, U, ldu, Vt, ldvt, work, 64, rwork, iwork, nothing) :
            lap(f, jz, m, nc, copy(A), lda, s, U, ldu, Vt, ldvt, work, 64, iwork, nothing)
        @test call('X', n, n, n, n, n) == -1
        @test call('A', -1, n, n, n, n) == -2
        @test call('A', n, -1, n, n, n) == -3
        @test call('A', n, n, n - 1, n, n) == -5
        @test call('A', n, n, n, n - 1, n) == -8
        @test call('A', n, n, n, n, n - 1) == -10
        @test call('N', n, n, n, 1, 1) == 0
        @test call('A', n, n, n, n, n) == 0
    end
    # trexc (compq, n, t, ldt, q, ldq, ifst, ilst, [work,] info): an ifst or ilst outside 1:n is
    # argument 7 or 8, and T is left as it was.
    for (T, f) in (
            (Float32, PureBLAS.strexc_64_), (Float64, PureBLAS.dtrexc_64_),
            (ComplexF32, PureBLAS.ctrexc_64_), (ComplexF64, PureBLAS.ztrexc_64_),
        )
        Tm = T[j >= i ? i + j : 0 for i in 1:n, j in 1:n]; Q = Matrix{T}(I, n, n); work = zeros(T, n)
        function call(cq, nn, ldt, ldq, ifst, ilst)
            Tc = copy(Tm); Qc = copy(Q)
            inf = T <: Complex ? lap(f, cq, nn, Tc, ldt, Qc, ldq, ifst, ilst, nothing) :
                lap(f, cq, nn, Tc, ldt, Qc, ldq, ifst, ilst, work, nothing)
            return inf, Tc == Tm
        end
        @test call('X', n, n, n, 1, 2) == (-1, true)
        @test call('V', -1, n, n, 1, 2) == (-2, true)
        @test call('V', n, n - 1, n, 1, 2) == (-4, true)
        @test call('V', n, n, n - 1, 1, 2) == (-6, true)
        @test call('N', n, n, 1, 0, 2) == (-7, true)
        @test call('V', n, n, n, n + 1, 2) == (-7, true)
        @test call('V', n, n, n, 1, 0) == (-8, true)
        @test call('V', n, n, n, 1, n + 1) == (-8, true)
        @test call('V', n, n, n, 1, n) == (0, false)
    end
    # trsen (job, compq, select, n, t, ldt, q, ldq, ...).
    let Tm = Float64[j >= i ? i + j : 0 for i in 1:n, j in 1:n], Q = Matrix{Float64}(I, n, n)
        sel = Int64[0, 1, 0, 0]; wr = zeros(n); wi = zeros(n); m = Int64[0]; s = zeros(1); sep = zeros(1)
        work = zeros(64); iwork = zeros(Int64, 64)
        call(jb, cq, nn, ldt, ldq) = lap(
            PureBLAS.dtrsen_64_, jb, cq, sel, nn, copy(Tm), ldt, copy(Q), ldq, wr, wi, m, s, sep, work, 64,
            iwork, 64, nothing, nothing
        )
        @test call('X', 'V', n, n, n) == -1
        @test call('N', 'X', n, n, n) == -2
        @test call('N', 'V', -1, n, n) == -4
        @test call('N', 'V', n, n - 1, n) == -6
        @test call('N', 'V', n, n, n - 1) == -8
        @test call('N', 'V', n, n, n) == 0
        Tz = ComplexF64.(Tm); Qz = ComplexF64.(Q); w = zeros(ComplexF64, n); wz = zeros(ComplexF64, 64)
        callz(jb, cq, nn, ldt, ldq) = lap(
            PureBLAS.ztrsen_64_, jb, cq, sel, nn, copy(Tz), ldt, copy(Qz), ldq, w, m, s, sep, wz, 64,
            nothing, nothing
        )
        @test callz('X', 'V', n, n, n) == -1
        @test callz('N', 'X', n, n, n) == -2
        @test callz('N', 'V', -1, n, n) == -4
        @test callz('N', 'V', n, n - 1, n) == -6
        @test callz('N', 'V', n, n, n - 1) == -8
        @test callz('N', 'V', n, n, n) == 0
    end
    # stein (n, d, e, m, w, iblock, isplit, z, ldz, work, iwork, ifail, info): w out of order within a
    # block is argument 5, iblock out of order or naming no block is argument 6, isplit is argument 7.
    let d = [2.0, 3.0, 4.0, 5.0], e = [0.5, 0.5, 0.5]
        w = sort!(eigvals(SymTridiagonal(d, e)))[1:2]
        z = zeros(n, 2); work = zeros(5n); iwork = zeros(Int64, n); ifail = zeros(Int64, 2)
        call(wv, ib, is) = lap(PureBLAS.dstein_64_, n, d, e, 2, wv, ib, is, z, n, work, iwork, ifail)
        @test call(w, Int64[1, 1], Int64[4, 0, 0, 0]) == 0
        @test call(reverse(w), Int64[1, 1], Int64[4, 0, 0, 0]) == -5
        @test call(w, Int64[2, 1], Int64[2, 4, 0, 0]) == -6
        @test call(w, Int64[1, 9], Int64[4, 0, 0, 0]) == -6
        @test call(w, Int64[1, 1], Int64[7, 0, 0, 0]) == -7
        @test call(w, Int64[1, 2], Int64[3, 2, 0, 0]) == -7
    end
end

@testitem "C interface: a numerical failure is info for C and the exception of that index for Julia" begin
    using PureBLAS, LinearAlgebra
    using LinearAlgebra: LAPACKException
    P = PureBLAS
    function lap(f, args...)                     # as in the item above
        boxes = Any[a isa Char ? UInt8[a] : a isa Int ? Int64[a] : a for a in args]
        info = Int64[77]
        ptrs = Any[b isa Array ? pointer(b) : Clong(1) for b in boxes]
        hid = findfirst(isnothing, boxes)
        at = isnothing(hid) ? length(ptrs) + 1 : hid
        insert!(ptrs, at, pointer(info))
        GC.@preserve boxes info f(ptrs...)
        return info[1]
    end
    # The identity with a -1 (Cholesky) or a 0 (triangular, LU) at diagonal position k.
    eye(T, n, k, v) = (A = Matrix{T}(I, n, n); A[k, k] = v; A)
    for (T, pre) in ((Float64, "d"), (ComplexF64, "z")), ul in ('L', 'U'), (n, k) in ((4, 3), (200, 150))
        c(r) = getfield(P, Symbol(pre, r, "_64_"))
        # potrf, posv: the leading minor of order k is not positive definite.
        A = eye(T, n, k, -1)
        @test lap(c("potrf"), ul, n, copy(A), n, nothing) == k
        @test_throws PosDefException(k) P.potrf!(copy(A); uplo = ul)
        B = ones(T, n, 2)
        @test lap(c("posv"), ul, n, 2, copy(A), n, B, n, nothing) == k
        @test all(isone, B)
        # pbtrf: the same matrix in band storage, narrow and wide.
        for kd in (1, min(40, n - 1))
            AB = zeros(T, kd + 1, n); AB[ul == 'L' ? 1 : kd + 1, :] .= 1; AB[ul == 'L' ? 1 : kd + 1, k] = -1
            @test lap(c("pbtrf"), ul, n, kd, copy(AB), kd + 1, nothing) == k
            @test_throws PosDefException(k) P.pbtrf!(copy(AB); uplo = ul)
        end
        # pptrf: the same matrix in packed storage.
        AP = zeros(T, n * (n + 1) ÷ 2)
        for j in 1:n
            AP[ul == 'L' ? 1 + (j - 1) * (2n - j + 2) ÷ 2 : j * (j + 1) ÷ 2] = j == k ? -1 : 1
        end
        @test lap(c("pptrf"), ul, n, copy(AP), nothing) == k
        @test_throws PosDefException(k) P.pptrf!(copy(AP); uplo = ul)
        # potri, trtri, trtrs: an exact zero on the diagonal of the factor.
        Z = eye(T, n, k, 0)
        @test lap(c("potri"), ul, n, copy(Z), n, nothing) == k
        @test_throws SingularException(k) P.potri!(copy(Z); uplo = ul)
        @test lap(c("trtri"), ul, 'N', n, copy(Z), n, nothing, nothing) == k
        @test_throws SingularException(k) P.trtri!(copy(Z); uplo = ul)
        @test lap(c("trtrs"), ul, 'N', 'N', n, 2, copy(Z), n, copy(B), n, nothing, nothing, nothing) == k
        @test_throws SingularException(k) P.trtrs!(copy(Z), copy(B); uplo = ul)
        # getri: U[k,k] = 0.
        ip = collect(Int64, 1:n)
        @test lap(c("getri"), n, copy(Z), n, ip, zeros(T, n), n) == k
        @test_throws SingularException(k) P.getri!(copy(Z), ip)
        # sytri (and hetri): a 1×1 block D[k,k] = 0.
        @test lap(c("sytri"), ul, n, copy(Z), n, ip, zeros(T, n), nothing) == k
        @test_throws SingularException(k) P.sytri!(copy(Z), ip; uplo = ul)
        if T <: Complex
            @test lap(c("hetri"), ul, n, copy(Z), n, ip, zeros(T, n), nothing) == k
            @test_throws SingularException(k) P.hetri!(copy(Z), ip; uplo = ul)
        end
        # gtsv, gttrf: a zero pivot of the tridiagonal identity.
        tri() = (zeros(T, n - 1), [j == k ? zero(T) : one(T) for j in 1:n], zeros(T, n - 1))
        @test lap(c("gtsv"), n, 2, tri()..., copy(B), n) == k
        @test_throws SingularException(k) P.gtsv!(tri()..., copy(B))
        @test lap(c("gttrf"), n, tri()..., zeros(T, n - 2), zeros(Int64, n)) == k
        @test_throws SingularException(k) P.gttrf!(tri()..., zeros(T, n - 2), zeros(Int64, n))
        # sygvd / hegvd: B is not positive definite at minor k, which LAPACK reports as n + k.
        if n == 4
            gv = T <: Complex ? "hegvd" : "sygvd"
            S = Matrix{T}(I, n, n); w = zeros(real(T), n); wk = zeros(T, 1); iw = zeros(Int64, 1)
            rest = T <: Complex ? (zeros(real(T), 1), 1, iw, 1) : (iw, 1)
            @test lap(c(gv), 1, 'V', ul, n, copy(S), n, copy(A), n, w, wk, 1, rest..., nothing, nothing) == n + k
            @test_throws PosDefException(k) getfield(P, Symbol(gv, "!"))(1, 'V', ul, copy(S), copy(A), w)
        end
    end
    for (T, pre) in ((Float64, "d"), (ComplexF64, "z"))
        c(r) = getfield(P, Symbol(pre, r, "_64_"))
        # gels: R of the QR factorization has an exact zero at (2, 2).
        A = zeros(T, 3, 2); A[1, 1] = 1; B = ones(T, 3, 1)
        @test lap(c("gels"), 'N', 3, 2, 1, copy(A), 3, copy(B), 3, zeros(T, 8), 8, nothing) == 2
        @test_throws SingularException(2) P.gels!('N', copy(A), copy(B))
        # gglse: B without full row rank is code 1, [A; B] without full column rank is code 2.
        for (Bc, code) in ((zeros(T, 1, 2), 1), (T[0 1], 2))
            Ag = zeros(T, 2, 2); Ag[:, 2] .= 1
            @test lap(c("gglse"), 2, 2, 1, copy(Ag), 2, copy(Bc), 1, ones(T, 2), ones(T, 1), zeros(T, 2), zeros(T, 8), 8) == code
            @test_throws LAPACKException(code) P.gglse!(copy(Ag), ones(T, 2), copy(Bc), ones(T, 1), zeros(T, 2))
        end
        # gebal: a NaN in A is dgebal's info = -3.
        An = ones(T, 3, 3); An[2, 3] = NaN
        @test lap(c("gebal"), 'B', 3, copy(An), 3, 0, 0, zeros(real(T), 3), nothing) == -3
        @test_throws "A contains NaN" P.gebal!(copy(An), zeros(real(T), 3))
        # geev: the same NaN, reported at A's position among dgeev's arguments.
        w = T <: Complex ? (zeros(T, 3),) : (zeros(T, 3), zeros(T, 3))
        rw = T <: Complex ? (zeros(real(T), 6),) : ()
        @test lap(c("geev"), 'N', 'N', 3, copy(An), 3, w..., zeros(T, 1, 1), 1, zeros(T, 1, 1), 1, zeros(T, 64), 64, rw..., nothing, nothing) == -4
        @test_throws "A contains NaN" P.geev!('N', 'N', copy(An))
    end
end

@testitem "C interface: a failing call allocates nothing" begin
    using PureBLAS, LinearAlgebra, StrictModeTest
    P = PureBLAS
    # The arguments of an entry as pointers, `info` at the place of `nothing`; `keep` holds their memory.
    function cargs(args...)
        keep = Any[a isa Char ? UInt8[a] : a isa Int ? Int64[a] : a for a in args]
        info = Int64[77]
        ptrs = Any[b isa Array ? pointer(b) : Clong(1) for b in keep]
        hid = findfirst(isnothing, keep)
        insert!(ptrs, isnothing(hid) ? length(ptrs) + 1 : hid, pointer(info))
        return Tuple(ptrs), info, keep
    end
    run!(f::F, ptrs::Tuple) where {F} = (f(ptrs...); nothing)
    # Every case leaves its arguments as they were, so the repeated calls fail in the same way. An
    # exception built and caught inside an entry would be an allocation of each of these calls.
    function failing(f, want, args...)
        ptrs, info, keep = cargs(args...)
        GC.@preserve keep begin
            @test_steady_state run!(f, ptrs)
        end
        return @test info[1] == want
    end
    eye(T, n, k, v) = (A = Matrix{T}(I, n, n); A[k, k] = v; A)
    for (T, pre) in ((Float64, "d"), (ComplexF64, "z")), ul in ('L', 'U'), (n, k) in ((4, 3), (200, 150))
        c(r) = getfield(P, Symbol(pre, r, "_64_"))
        A = eye(T, n, k, -1); Z = eye(T, n, k, 0); B = ones(T, n, 2); ip = collect(Int64, 1:n)
        failing(c("potrf"), k, ul, n, A, n, nothing)
        failing(c("potrf"), -2, ul, -1, A, n, nothing)                       # an invalid argument
        failing(c("posv"), k, ul, n, 2, A, n, B, n, nothing)
        kd = min(40, n - 1)
        AB = zeros(T, kd + 1, n); AB[ul == 'L' ? 1 : kd + 1, :] .= 1; AB[ul == 'L' ? 1 : kd + 1, k] = -1
        failing(c("pbtrf"), k, ul, n, kd, AB, kd + 1, nothing)
        failing(c("pbtrf"), -3, ul, n, -1, AB, kd + 1, nothing)
        AP = zeros(T, n * (n + 1) ÷ 2)
        for j in 1:n
            AP[ul == 'L' ? 1 + (j - 1) * (2n - j + 2) ÷ 2 : j * (j + 1) ÷ 2] = j == k ? -1 : 1
        end
        failing(c("pptrf"), k, ul, n, AP, nothing)
        failing(c("potri"), k, ul, n, Z, n, nothing)
        failing(c("trtri"), k, ul, 'N', n, Z, n, nothing, nothing)
        failing(c("trtrs"), k, ul, 'N', 'N', n, 2, Z, n, B, n, nothing, nothing, nothing)
        failing(c("trtrs"), -4, ul, 'N', 'N', -1, 2, Z, n, B, n, nothing, nothing, nothing)
        failing(c("getri"), k, n, Z, n, ip, zeros(T, n), n)
        failing(c("getri"), -1, -1, Z, n, ip, zeros(T, n), n)
        failing(c("sytri"), k, ul, n, Z, n, ip, zeros(T, n), nothing)
        T <: Complex && failing(c("hetri"), k, ul, n, Z, n, ip, zeros(T, n), nothing)
        tri = (zeros(T, n - 1), [j == k ? zero(T) : one(T) for j in 1:n], zeros(T, n - 1))
        failing(c("gtsv"), k, n, 2, tri..., B, n)
        failing(c("gttrf"), k, n, tri..., zeros(T, n - 2), zeros(Int64, n))
        gv = T <: Complex ? "hegvd" : "sygvd"
        S = Matrix{T}(I, n, n); lw = 2n * n + 6n + 1; liw = 5n + 3
        rest = T <: Complex ? (zeros(real(T), lw), lw, zeros(Int64, liw), liw) : (zeros(Int64, liw), liw)
        failing(c(gv), n + k, 1, 'V', ul, n, S, n, A, n, zeros(real(T), n), zeros(T, lw), lw, rest..., nothing, nothing)
    end
    for (T, pre) in ((Float64, "d"), (ComplexF64, "z"))
        c(r) = getfield(P, Symbol(pre, r, "_64_"))
        # gglse: B without full row rank, found before A or c is used for the solution.
        Ag = zeros(T, 2, 2); Ag[:, 2] .= 1
        failing(c("gglse"), 1, 2, 2, 1, Ag, 2, zeros(T, 1, 2), 1, zeros(T, 2), ones(T, 1), zeros(T, 2), zeros(T, 8), 8)
        # gebal: a NaN in A.
        An = ones(T, 3, 3); An[2, 3] = NaN
        failing(c("gebal"), -3, 'B', 3, An, 3, 0, 0, zeros(real(T), 3), nothing)
    end
end

@testitem "activate(): undone with no library to reload" begin
    using PureBLAS, LinearAlgebra
    fwd(name) = BLAS.lbt_get_forward(name, Int32(BLAS.LBT_INTERFACE_ILP64), Int32(BLAS.LBT_F2C_PLAIN))
    libs = [(l.libname, l.suffix) for l in BLAS.get_config().loaded_libs]
    before = fwd("dgemm_")
    PureBLAS.activate()
    try
        @test fwd("dgemm_") == PureBLAS._OUR_PTRS["dgemm_"]
        # The state `activate()` records when libblastrampoline has no library loaded.
        empty!(PureBLAS._PREV_LIBS)
        names = collect(keys(PureBLAS._OUR_PTRS))
        PureBLAS._restore_prev_libs!()
        dflt = BLAS.lbt_get_default_func()
        @test all(name -> fwd(name) == dflt, names)
        @test !PureBLAS.is_active()
        @test isempty(PureBLAS._OUR_PTRS)
    finally
        for (i, (path, suffix)) in enumerate(libs)
            BLAS.lbt_forward(path; clear = i == 1, suffix_hint = suffix)
        end
    end
    @test fwd("dgemm_") == before
    @test [1.0 2.0; 3.0 4.0] * [1.0 0.0; 0.0 1.0] == [1.0 2.0; 3.0 4.0]
end

@testitem "C interface: an error inside an entry is a status for C and an exception for Julia" begin
    using PureBLAS
    # An entry whose body throws, defined with the macro every LAPACK entry uses.
    @eval PureBLAS @_cabi_lapack function testonly_throw_64_(what::Ptr{Int64}, info::Ptr{Int64})::Cvoid
        isone(unsafe_load(what)) ? throw(InterruptException()) : error("inside")
    end
    f = @invokelatest getfield(PureBLAS, :testonly_throw_64_)
    info = Int64[7]; w = Int64[0]
    GC.@preserve info w begin
        Base.invokelatest(f, pointer(w), pointer(info))
        @test info[1] == -1000
        was = PureBLAS._ACTIVE[]
        try
            PureBLAS._ACTIVE[] = true
            @test_throws "inside" Base.invokelatest(f, pointer(w), pointer(info))
            w[1] = 1
            @test_throws InterruptException Base.invokelatest(f, pointer(w), pointer(info))
        finally
            PureBLAS._ACTIVE[] = was
        end
    end
end
