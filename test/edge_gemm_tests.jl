# Edge cases of `gemm!`, the worker pool's cooperative A-pack, and the Apple SME routes: empty shapes,
# operands of mixed element type, operands without strides, option validation, dual α/β with a zero
# value, and column slices that need different numbers of `jc` blocks.

@testmodule EdgeGemmChild begin
    export run_child
    # Run `script` in a child Julia with `threads` threads and kill it when it prints nothing for `stall`
    # seconds. A worker waiting at a pool barrier spins and ignores SIGTERM, so a hang has to be a failed
    # test in the parent, not a suite that never ends. The deadline is per printed line: a slow runner
    # keeps printing cases, a hang stops.
    function run_child(script::String; threads::Int = 4, stall::Int = 180)
        env = copy(ENV)
        env["PUREBLAS_MT_ALL_THREADS"] = "1"     # every Julia thread may be a worker, whatever the core count
        cmd = `$(Base.julia_cmd()) --code-coverage=none -t $threads --project=$(Base.active_project()) -e $script`
        proc = open(pipeline(setenv(cmd, env); stderr = devnull))
        lines = String[]
        lastline = Ref(time())
        reader = @async for l in eachline(proc)
            push!(lines, l)
            lastline[] = time()
        end
        finished = true
        while !process_exited(proc)
            sleep(1)
            if time() - lastline[] > stall
                finished = false
                kill(proc, Base.SIGKILL)
                break
            end
        end
        wait(proc)
        wait(reader)
        return (; finished, ok = success(proc), lines)
    end
end

# Two or three workers whose column slices differ by one `_NR` block across a multiple of the `jc`
# block width: one slice is a single `jc` block and its neighbor is two. Every worker must still meet
# the others the same number of times, or the call never returns.
@testitem "edge gemm: slices with different jc block counts finish, bitwise equal to serial" setup = [EdgeGemmChild] begin
    script = """
    using PureBLAS, Random
    const P = PureBLAS
    c = (P._NC ÷ P._NR) * P._NR
    for T in (Float64, Float32), nw in (2, 3), (tb, al, be) in (('N', 1.0, 0.0), ('T', 0.7, 0.3))
        rng = MersenneTwister(11)
        m = 500; k = 500; n = nw * c + 4
        A = randn(rng, T, m, k)
        B = tb == 'N' ? randn(rng, T, k, n) : randn(rng, T, n, k)
        C0 = randn(rng, T, m, n)
        P.set_num_threads(1)
        C1 = P.gemm!(copy(C0), A, B; alpha = T(al), beta = T(be), transB = tb)
        P.set_num_threads(nw) == nw || error("no pool")
        split = P._gemm_workers(m, n, k) == nw &&
            !P._strassen_owns(T, m, n, k, false, tb != 'N', A, B, P._STR_FLOOR) &&
            !P._sme_owns(T, m, n, k, false, tb != 'N', false, false, C0, A, B)
        counts = [cld(l, P._gemm_nc(l, P._NR)) for l in (P._gemm_chunk(n, nw, i)[2] for i in 1:nw)]
        g0 = @atomic P._gemm_pool(T).gen
        C = P.gemm!(copy(C0), A, B; alpha = T(al), beta = T(be), transB = tb)
        used = (@atomic P._gemm_pool(T).gen) != g0
        println("CASE ", T, " ", nw, " ", tb, " split=", split, " used=", used,
            " uneven=", minimum(counts) != maximum(counts), " equal=", C == C1)
        flush(stdout)
    end
    println("DONE")
    """
    r = run_child(script)
    cases = [l for l in r.lines if startswith(l, "CASE ")]
    r.finished || @info "threaded gemm child killed at the deadline" last_case = isempty(cases) ? "none" : last(cases)
    @test r.finished
    @test r.ok
    @test "DONE" in r.lines
    @test length(cases) == 2 * 2 * 2
    @test all(endswith("equal=true"), cases)
    @test all(contains("uneven=true"), cases)
    # Where the shape is column-split at all (neither Strassen nor SME owns it), the pool must have run.
    splitcases = [l for l in cases if occursin("split=true", l)]
    @test all(contains("used=true"), splitcases)
    isempty(splitcases) && @test_skip !isempty(splitcases)
end

# getrf's look-ahead shares the A-pack among `nw - 1` update workers. The trailing widths below
# straddle a multiple of the `jc` block width for two update workers, in steps finer than one block.
@testitem "edge gemm: wide getrf with look-ahead finishes, bitwise equal to serial" setup = [EdgeGemmChild] begin
    script = """
    using PureBLAS, Random
    const P = PureBLAS
    c = (P._NC ÷ P._NR) * P._NR
    m = 400
    for d in 0:8:56
        rng = MersenneTwister(5)
        n = 4 * c + m + d
        A0 = randn(rng, m, n)
        P.set_num_threads(1)
        A1 = copy(A0); P.getrf!(A1)
        P.set_num_threads(3) == 3 || error("no pool")
        g0 = @atomic P._gemm_pool(Float64).gen
        A3 = copy(A0); P.getrf!(A3)
        println("CASE ", d, " used=", (@atomic P._gemm_pool(Float64).gen) != g0, " equal=", A3 == A1)
        flush(stdout)
    end
    println("DONE")
    """
    r = run_child(script)
    cases = [l for l in r.lines if startswith(l, "CASE ")]
    r.finished || @info "threaded getrf child killed at the deadline" last_case = isempty(cases) ? "none" : last(cases)
    @test r.finished
    @test r.ok
    @test "DONE" in r.lines
    @test length(cases) == 8
    @test all(endswith("equal=true"), cases)
    # A getrf that never asked the pool proves nothing about the look-ahead: say so instead of passing.
    any(contains("used=true"), cases) || @test_skip any(contains("used=true"), cases)
end

@testitem "edge gemm: the shared-pack worker count is nw only when every chunk has columns" begin
    using PureBLAS
    P = PureBLAS
    for nw in 2:9, n in 0:(12 * P._NR)
        lens = [P._gemm_chunk(n, nw, i)[2] for i in 1:nw]
        @test sum(lens) == n
        @test (P._gemm_coop_nw(n, nw) == nw) == all(>(0), lens)
        @test P._gemm_coop_nw(n, nw) in (1, nw)
    end
    # No columns: a positive block width, so a caller's `jc` loop ends without dividing by it.
    @test P._gemm_nc(0, P._NR) > 0
end

@testitem "edge gemm: an empty C returns without work on every route" begin
    using PureBLAS, ForwardDiff
    P = PureBLAS
    D = ForwardDiff.Dual{Nothing, Float64, 1}
    for T in (Float64, Float32, ComplexF64, ComplexF32, D)
        u = (T <: Complex ? P._CGEMM_UNPACK_MAX : P._GEMM_UNPACK_MAX) + 1
        for (ta, tb) in (('N', 'N'), ('T', 'N'), ('N', 'T'), ('C', 'C')), (m, n, k) in ((u, 0, u), (0, u, u))
            A = ta == 'N' ? zeros(T, m, k) : zeros(T, k, m)
            B = tb == 'N' ? zeros(T, k, n) : zeros(T, n, k)
            C = zeros(T, m, n)
            @test PureBLAS.gemm!(C, A, B; transA = ta, transB = tb) === C
        end
    end
    u = P._GEMM_UNPACK_MAX + 1
    # The entry the C interface shares with `gemm!`, and the core the LAPACK drivers call.
    for (m, n) in ((u, 0), (0, u))
        C = zeros(m, n); A = zeros(m, u); B = zeros(u, n)
        @test P._gemm_strided!(C, A, B, 1.0, 0.0, false, false, false, false, m, n, u, 1) === C
        P._gemm_core!(C, A, B, 1.0, 0.0, false, false, false, false)
        Cc = zeros(ComplexF64, m, n); Ac = zeros(ComplexF64, m, u); Bc = zeros(ComplexF64, u, n)
        P._gemm_core!(Cc, Ac, Bc, 1.0 + 0.0im, 0.0 + 0.0im, false, false, false, false)
        @test size(C) == (m, n) && size(Cc) == (m, n)
    end
end

@testitem "edge gemm: operands of mixed element type" begin
    using PureBLAS, Random
    P = PureBLAS
    rng = MersenneTwister(1)
    naive(A, B) = [sum(A[i, p] * B[p, j] for p in axes(A, 2)) for i in axes(A, 1), j in axes(B, 2)]
    for n in (8, 64, 96, 150)
        Ar = randn(rng, n, n); Bc = randn(rng, ComplexF64, n, n)
        @test P.gemm(Ar, Bc) ≈ naive(Ar, Bc)
        @test P.gemm(Bc, Ar) ≈ naive(Bc, Ar)
        @test P.gemm(Ar, Bc; transA = 'T', transB = 'C') ≈ naive(permutedims(Ar), conj.(permutedims(Bc)))
        A32c = randn(rng, ComplexF32, n, n)
        @test P.gemm!(zeros(ComplexF64, n, n), A32c, Bc) ≈ naive(A32c, Bc)
        A32 = randn(rng, Float32, n, n); B64 = randn(rng, n, n)
        @test P.gemm(A32, B64) ≈ naive(A32, B64)
        @test P.gemm!(zeros(n, n), B64, A32) ≈ naive(B64, A32)
        @test P.gemm!(zeros(Float32, n, n), B64, A32) ≈ naive(B64, A32) rtol = 1.0e-4
    end
    n = 96
    C64 = zeros(n, n); C32 = zeros(Float32, n, n)
    @test !P._sme_eligible(Float64, n, n, n, false, false, false, false, C64, C32, C64)
    @test !P._sme_eligible(Float64, n, n, n, false, false, false, false, C64, C64, C32)
    @test !P._sme_eligible(Float32, n, n, n, false, false, false, false, C32, C64, C32)
    @test !P._sme_eligible(Float64, n, n, n, false, false, false, false, C32, C64, C64)
end

@testitem "edge gemm: B without strides, and a C that is a view" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    rng = MersenneTwister(2)
    for T in (Float64, Float32), n in (8, P._GEMM_UNPACK_MAX + 1)
        A = randn(rng, T, n, n)
        S = Symmetric(randn(rng, T, n, n))
        @test P.gemm!(zeros(T, n, n), A, S) ≈ A * Matrix(S)
        idx = collect(1:n)
        B0 = randn(rng, T, n, n + 5)
        V = view(B0, :, idx)                       # a vector index: no strides
        @test P.gemm!(zeros(T, n, n), A, V) ≈ A * Matrix(V)
        Bt0 = randn(rng, T, n + 5, n)
        Vt = view(Bt0, idx, :)
        @test P.gemm!(zeros(T, n, n), A, Vt; transB = 'T') ≈ A * transpose(Matrix(Vt))
        @test P.gemm!(zeros(T, n, n), A, Vt; transA = 'T', transB = 'T') ≈ transpose(A) * transpose(Matrix(Vt))
        # C as an interior view: the frame around it stays as it was.
        Cbig = fill(T(7), n + 2, n + 2)
        Cv = view(Cbig, 2:(n + 1), 2:(n + 1))
        P.gemm!(Cv, A, S)
        @test Cv ≈ A * Matrix(S)
        @test all(==(T(7)), Cbig[1, :]) && all(==(T(7)), Cbig[end, :])
        @test all(==(T(7)), Cbig[:, 1]) && all(==(T(7)), Cbig[:, end])
    end
end

@testitem "edge gemm: transA and transB accept only N, T, C" begin
    using PureBLAS
    A = ones(3, 3); B = ones(3, 3); C = zeros(3, 3)
    for bad in ('X', 'h', '1')
        @test_throws ArgumentError PureBLAS.gemm!(C, A, B; transA = bad)
        @test_throws ArgumentError PureBLAS.gemm!(C, A, B; transB = bad)
        @test_throws ArgumentError PureBLAS.gemm(A, B; transA = bad)
    end
    @test_throws "must each be 'N', 'T' or 'C'" PureBLAS.gemm!(C, A, B; transA = 'X')
    @test all(iszero, C)                                   # rejected before the first write
    # A lowercase letter means what its uppercase means, on rectangular and complex operands.
    R = [complex(i + 0.5 * j, i - j) for i in 1:2, j in 1:3]
    S = [complex(i - 0.25 * j, 2.0 * i * j) for i in 1:2, j in 1:2]
    for (lo, up) in (('n', 'N'), ('t', 'T'), ('c', 'C'))
        @test PureBLAS.gemm(S, S; transA = lo) == PureBLAS.gemm(S, S; transA = up)
        @test PureBLAS.gemm(S, S; transB = lo) == PureBLAS.gemm(S, S; transB = up)
        @test PureBLAS.gemm(S, R; transA = lo, transB = 'n') == PureBLAS.gemm(S, R; transA = up)
        if lo != 'n'      # the result is sized from the letter: 3 x 3 and 2 x 2
            @test PureBLAS.gemm(R, R; transA = lo) == PureBLAS.gemm(R, R; transA = up)
            @test PureBLAS.gemm(R, R; transB = lo) == PureBLAS.gemm(R, R; transB = up)
        end
    end
    @test PureBLAS.gemm(S, S; transA = 'c') != PureBLAS.gemm(S, S; transA = 'T')
    Ac = fill(1.0 + 2.0im, 3, 3); Cc = zeros(ComplexF64, 3, 3)
    @test PureBLAS.gemm!(Cc, Ac, Ac; transA = 'C') == fill(3 * (1.0 - 2.0im) * (1.0 + 2.0im), 3, 3)
end

@testitem "edge gemm: dual alpha and beta with zero value keep their partials" begin
    using PureBLAS, ForwardDiff
    val(X) = ForwardDiff.value.(X)
    par(X, q) = ForwardDiff.partials.(X, q)
    for N in (1, 3), (m, n, k) in ((5, 4, 3), (9, 8, 7))
        D = ForwardDiff.Dual{Nothing, Float64, N}
        mk(v, p) = D(v, ForwardDiff.Partials(ntuple(i -> p * i, N)))
        rnd(r, c) = [mk(randn(), randn()) for _ in 1:r, _ in 1:c]
        A = rnd(m, k); B = rnd(k, n); C0 = rnd(m, n)
        for (al, be) in (
                (mk(0.0, 1.0), mk(1.0, 0.0)), (mk(1.0, 0.5), mk(0.0, 2.0)),
                (mk(0.0, 1.5), mk(0.0, -0.5)), (mk(0.0, 0.0), mk(0.5, 0.25)),
            )
            want = [al * sum(A[i, p] * B[p, j] for p in 1:k) + be * C0[i, j] for i in 1:m, j in 1:n]
            got = PureBLAS.gemm!(copy(C0), A, B; alpha = al, beta = be)
            @test val(got) ≈ val(want) atol = 1.0e-12
            for q in 1:N
                @test par(got, q) ≈ par(want, q) atol = 1.0e-12
            end
        end
        # α zero in value and partial: A and B are not referenced, so a NaN in A stays out of C.
        An = copy(A); An[1, 1] = mk(NaN, NaN)
        be = mk(0.5, 0.25)
        got = PureBLAS.gemm!(copy(C0), An, B; alpha = mk(0.0, 0.0), beta = be)
        want = be .* C0
        @test val(got) ≈ val(want)
        for q in 1:N
            @test par(got, q) ≈ par(want, q)
        end
    end
end

@testitem "edge gemm: a trailing update routes from nroute at every thread count" begin
    using PureBLAS, Random
    P = PureBLAS
    # A piece small enough for the unpacked kernel, of an update wide enough for the blocked one.
    s = P._GEMM_UNPACK_MAX ÷ 2; nroute = 8 * P._GEMM_UNPACK_MAX
    ran = Ref(false)
    if Threads.nthreads() >= 2 && s > P._GEMM_MR1_MAX
        try
            if P.set_num_threads(2) == 2 && P._gemm_workers(s, nroute, s) > 1
                rng = MersenneTwister(4)
                A = randn(rng, s, s); B = randn(rng, s, s); C0 = randn(rng, s, s)
                C2 = P._gemm_trailing!(copy(C0), A, B, 0.7, 0.3, false, false; nroute)
                P.set_num_threads(1)
                C1 = P._gemm_trailing!(copy(C0), A, B, 0.7, 0.3, false, false; nroute)
                @test C2 == C1
                ran[] = true
            end
        finally
            P.set_num_threads(1)
        end
    end
    ran[] || @test_skip ran[]
end

@testitem "edge gemm: threaded level-1 takes PtrVector and mixed carriers" begin
    using PureBLAS
    P = PureBLAS
    ran = Ref(false)
    if Threads.nthreads() >= 2
        try
            if P.set_num_threads(2) == 2
                n = 1 << 18
                x0 = [1.0e-3 * i - 100.0 for i in 1:n]; y0 = [0.5 - 2.0e-3 * i for i in 1:n]
                # References through dense arrays, the carrier every one of these kernels accepts.
                yr = copy(y0); P._scal!(n, 0.5, yr, 1); P._axpy!(n, 0.25, x0, 1, yr, 1)
                x = copy(x0); y = copy(y0)
                g0 = @atomic P._gemm_pool(Float64).gen
                GC.@preserve x y begin
                    px = P.PtrVector(pointer(x), n); py = P.PtrVector(pointer(y), n)
                    P._scal!(n, 0.5, py, 1)                    # PtrVector
                    P._axpy!(n, 0.25, px, 1, y, 1)             # PtrVector with a dense array
                    @test y == yr
                    P._axpy!(n, 0.25, pointer(x), 1, py, 1)    # raw pointer with a PtrVector
                    P._axpy!(n, 0.25, x0, 1, yr, 1)
                    @test y == yr
                    @test P._dotu(n, px, 1, y, 1) == P._dotu(n, x0, 1, yr, 1)
                    @test P._dotu(n, x, 1, py, 1) == P._dotu(n, x0, 1, yr, 1)
                    @test P._asum(n, px, 1) == P._asum(n, x0, 1)
                    @test P._nrm2(n, px, 1) == P._nrm2(n, x0, 1)
                    @test P._iamax(n, px, 1) == P._iamax(n, x0, 1)
                    P._swap!(n, px, 1, y, 1)
                    @test x == yr && y == x0
                    P._copy!(n, py, 1, x, 1)
                    @test x == x0
                end
                # On SME hardware these lengths belong to the coprocessor and the pool is not asked.
                P._SME_F64 || @test (@atomic P._gemm_pool(Float64).gen) != g0
                ran[] = true
            end
        finally
            P.set_num_threads(1)
        end
    end
    ran[] || @test_skip ran[]
end

# Runs only where the SME kernels exist. The self-test covers every published Float64 kernel; the
# gemv-T shape is above the resident cut, the one arm the self-test does not reach.
@testitem "edge sme: self-test, and gemv-T above the resident cut" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    if P._SME_F64 && P._SME_GEMVT_ENTRY[] != C_NULL
        @test P._sme_selftest() < 1.0e-12
        m = 2048; n = cld(P._SME_GEMVT_RESIDENT_MAX, 8 * m) + 37
        A = [sin(i + 0.37 * j) for i in 1:m, j in 1:n]
        x = [cos(0.11 * i) for i in 1:m]; y0 = [0.01 * j for j in 1:n]
        for bet in (0.0, 0.5)
            y = P._sme_gemvt!(m, n, 1.25, A, x, bet, copy(y0))
            @test y ≈ 1.25 .* (transpose(A) * x) .+ bet .* y0 rtol = 1.0e-12
        end
    else
        @test_skip P._SME_F64
    end
end
