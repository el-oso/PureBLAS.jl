# The scratch query (src/scratch.jl): `scratch_bytes`, `reserve!`, `release!`.
#
# What each part holds:
#   * the registry is complete — a `Base.OncePer*` owner in `src/` that the accounting does not know
#     would make `scratch_bytes` under-report and `release!` leave memory behind, with no failure;
#   * for each routine, `release!` leaves 0 bytes, the bytes `reserve!` reports are enough (the first
#     call after it allocates 0 bytes and grows nothing), and the released memory is really gone (the
#     next call allocates again);
#   * with the thread pool on, the same accounting reaches the workers, and a release between two
#     threaded calls does not change a bit of the result.

@testitem "Scratch query: every OncePer* owner in src/ is registered" begin
    const P = PureBLAS
    # Fixed-length caches, indexed without a size test: not counted and never released (src/scratch.jl).
    not_scratch = (:_TRSV_RRCP64, :_TRSV_RRCP32, :_TRSV_RCP64, :_TRSV_RCP32)
    registered = Any[P._SCRATCH_TASK..., P._SCRATCH_THREAD..., P._SCRATCH_PROCESS...]
    pat = r"^\s*const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*Base\.OncePer(Task|Thread|Process)\b"
    src = normpath(joinpath(@__DIR__, "..", "src"))
    found = Symbol[]
    for (r, _, fs) in walkdir(src), f in fs
        endswith(f, ".jl") || continue
        for ln in eachline(joinpath(r, f))
            m = match(pat, ln)
            isnothing(m) || push!(found, Symbol(m.captures[1]))
        end
    end
    @test length(found) > 40                      # the scan itself works
    missing_owners = [s for s in found if !(s in not_scratch) && !any(o -> o === getfield(P, s), registered)]
    @test isempty(missing_owners)
    @test all(s -> isdefined(P, s), not_scratch)  # a stale exclusion fails too
    @test Base.ispublic(P, :scratch_bytes) && Base.ispublic(P, :reserve!) && Base.ispublic(P, :release!)
end

@testitem "Scratch query: reserve! makes the first call allocation-free, release! gives it all back" begin
    using LinearAlgebra, ForwardDiff
    const P = PureBLAS

    # One step per routine: restore the operands, make the call, return nothing. Operands travel as one
    # concretely typed tuple so that `@allocated` sits in a compiled function and measures the call only.
    c_gemm((C, A, B)) = (P.gemm!(C, A, B); nothing)
    c_gemm_t((C, A, B)) = (P.gemm!(C, A, B; alpha = 2.5, beta = 0.5, transB = 'T'); nothing)
    c_trsm((Bw, B0, A, side)) =
        (copyto!(Bw, B0); P.trsm!(Bw, A; side = side, uplo = 'L', transA = 'N', diag = 'N', alpha = one(eltype(A))); nothing)
    c_trmm((Bw, B0, A, side)) =
        (copyto!(Bw, B0); P.trmm!(Bw, A; side = side, uplo = 'L', transA = 'N', diag = 'N', alpha = one(eltype(A))); nothing)
    c_syr2k((C, A, B)) = (P.syr2k!(C, A, B; uplo = 'L', trans = 'N', alpha = 1.0, beta = 1.0); nothing)
    c_symm((C, A, B)) = (P.symm!(C, A, B; side = 'L', uplo = 'L', alpha = 1.0, beta = 0.0); nothing)
    c_symv((y, A, x)) = (P.symv!(y, A, x; uplo = 'L', alpha = 1.5, beta = 0.5); nothing)
    c_trmv((xw, x0, A)) = (copyto!(xw, x0); P.trmv!(A, xw; uplo = 'L', trans = 'N', diag = 'N'); nothing)
    c_potrf((A, A0)) = (copyto!(A, A0); P.potrf!(A; uplo = 'L'); nothing)
    c_getrf((A, A0, ip)) = (copyto!(A, A0); P.getrf!(A, ip); nothing)
    c_geqrf((A, A0, tau)) = (copyto!(A, A0); P.geqrf!(A, tau); nothing)
    c_gesvd((A, A0, U, S, Vt)) = (copyto!(A, A0); P.gesvd!(A, U, S, Vt); nothing)
    c_sygvd((A, A0, B, B0, w)) = (copyto!(A, A0); copyto!(B, B0); P.sygvd!(1, 'V', 'L', A, B, w); nothing)
    c_hegvd((A, A0, B, B0, w)) = (copyto!(A, A0); copyto!(B, B0); P.hegvd!(1, 'V', 'L', A, B, w); nothing)
    c_geev((A, A0, wr, wi, VL, VR, sc)) = (copyto!(A, A0); P.geev!('N', 'V', A, wr, wi, VL, VR, sc); nothing)
    c_gees((A, A0, w, VS, sc)) = (copyto!(A, A0); P.gees!('V', A, w, VS, sc); nothing)

    alloc(f::F, ops::O) where {F, O} = @allocated f(ops)

    # Returns the bytes `f(ops)` needs, after checking every claim about them.
    function check(f::F, ops::O) where {F, O}
        g = () -> f(ops)
        f(ops)                                   # compile
        P.release!()
        @test iszero(P.scratch_bytes())
        b = P.reserve!(g)
        @test iszero(alloc(f, ops))              # the FIRST call after reserving
        @test P.scratch_bytes() == b             # and it needed no more than was reported
        P.release!()
        @test iszero(P.scratch_bytes())
        b > 0 && @test alloc(f, ops) > 0         # the released scratch has to be acquired again
        P.release!()
        @test P.reserve!(g) == b                 # the report is a function of the call
        return b
    end

    tri(T, s) = (
        M = tril(randn(T, s, s)); for i in axes(M, 1)
            M[i, i] += s
        end; M
    )
    spd(T, s) = (M = randn(T, s, s); M * M' + s * I)

    P.set_num_threads(1)

    n = 128
    for T in (Float64, ComplexF64)
        At = randn(T, n, n); Bt = randn(T, n, n); Lt = tri(T, n)
        check(c_gemm, (zeros(T, n, n), At, Bt))
        for side in ('L', 'R')
            check(c_trsm, (similar(Bt), Bt, Lt, side))
            check(c_trmm, (similar(Bt), Bt, Lt, side))
        end
    end
    A = randn(n, n); B = randn(n, n); C = zeros(n, n); L = tri(Float64, n); x = randn(n)
    check(c_gemm_t, (C, A, B))
    check(c_syr2k, (C, A, B))
    check(c_symm, (C, A, B))
    check(c_symv, (zeros(n), A, x))
    check(c_trmv, (similar(x), x, L))

    # A Dual element type: the owners that are keyed by element type at run time.
    nd = 32
    Ad = ForwardDiff.Dual{Nothing}.(randn(nd, nd), randn(nd, nd)); Bd = ForwardDiff.Dual{Nothing}.(randn(nd, nd), randn(nd, nd))
    check(c_gemm, (zeros(eltype(Ad), nd, nd), Ad, Bd))

    S0 = spd(Float64, 64)
    check(c_potrf, (similar(S0), S0))
    for k in (64, 512)       # 512 takes the padded-LU scratch and the blocked QR path
        M0 = randn(k, k)
        bk = check(c_getrf, (similar(M0), M0, Vector{Int}(undef, k)))
        k == 512 && @test bk > 0
        check(c_geqrf, (similar(M0), M0, Vector{Float64}(undef, k)))
    end
    Z0 = randn(ComplexF64, 256, 256)
    check(c_getrf, (similar(Z0), Z0, Vector{Int}(undef, 256)))
    check(c_geqrf, (similar(Z0), Z0, Vector{ComplexF64}(undef, 256)))

    m = 64
    A0 = randn(m, m)
    @test check(c_gesvd, (similar(A0), A0, zeros(m, m), zeros(m), zeros(m, m))) > 0
    G0 = spd(Float64, m); H0 = spd(Float64, m)
    check(c_sygvd, (similar(G0), G0, similar(H0), H0, zeros(m)))
    Gz = spd(ComplexF64, m); Hz = spd(ComplexF64, m)
    check(c_hegvd, (similar(Gz), Gz, similar(Hz), Hz, zeros(m)))
    E0 = randn(m, m)
    check(c_geev, (similar(E0), E0, zeros(m), zeros(m), zeros(m, 0), zeros(m, m), zeros(m)))
    check(c_gees, (similar(E0), E0, Vector{ComplexF64}(undef, m), zeros(m, m), zeros(m)))

    # A smaller call after a larger reservation needs nothing more.
    X0 = randn(512, 512); x0 = randn(200, 200)
    big = (similar(X0), X0, Vector{Int}(undef, 512)); small = (similar(x0), x0, Vector{Int}(undef, 200))
    c_getrf(small)                               # compile at this shape
    P.release!()
    breserved = P.reserve!(() -> c_getrf(big))
    @test iszero(alloc(c_getrf, small))
    @test P.scratch_bytes() == breserved

    # `release!` refuses to run under a threaded call, which holds the pool claim.
    P._MT_CLAIM[] = true
    try
        @test_throws "the thread pool is in use" P.release!()
    finally
        P._MT_CLAIM[] = false
    end
    P.release!()
end

@testitem "Scratch query: the accounting reaches the pool workers" begin
    const P = PureBLAS
    nt = Threads.nthreads()
    if nt >= 2
        P.set_num_threads(nt) > 1 || error("no pool")
        try
            n = 768
            A = randn(n, n); B = randn(n, n); C = zeros(n, n)
            step() = (P.gemm!(C, A, B); nothing)
            step(); C0 = copy(C)
            P.release!()
            @test iszero(P.scratch_bytes())
            b = P.reserve!(step)
            @test b > 0
            step()
            @test P.scratch_bytes() == b         # a further call grows no owner, on any thread or worker
            @test reinterpret(UInt64, C) == reinterpret(UInt64, C0)
            P.release!()
            @test iszero(P.scratch_bytes())
            step()                               # workers start again from empty scratch
            @test reinterpret(UInt64, C) == reinterpret(UInt64, C0)
        finally
            P.set_num_threads(1)
            P.release!()
        end
    else
        @test_skip nt >= 2
    end
end
