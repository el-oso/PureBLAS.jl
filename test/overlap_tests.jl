# Overlap checks (src/overlap.jl): the `_overlap` predicate against the memory it describes, and the
# native entry points that throw when an output shares memory with an input.

@testmodule OverlapOracle begin
    # Ground truth by writing: zero the buffers, set every element of `a`, and see whether `b` changed.
    function shares(bufs, a, b)
        foreach(B -> fill!(B, 0), bufs)
        isempty(a) || fill!(a, 1)
        return any(!iszero, b)
    end
end

@testitem "overlap: _overlap agrees with the element sets" setup = [OverlapOracle] begin
    using PureBLAS
    P = PureBLAS
    A = zeros(7, 6); B = zeros(7, 6); v = vec(A)
    GC.@preserve A begin
        ops = Any[
            A, B, v,
            view(A, 1:3, 1:2), view(A, 4:7, 1:2), view(A, 3:5, 2:4), view(A, 1:7, 3:6), view(A, 2:2, 1:6),
            view(A, 4:7, 3:6), view(A, 1:3, 4:4), view(A, 5:4, 1:6), view(A, 1:7, 3:2), view(B, 2:5, 2:5),
            view(A, 7:-1:4, 1:3), view(A, 1:3, 6:-1:4), view(A, 3:-1:1, 5:-1:2),          # reversed blocks
            view(A, 2, :), view(A, 5, 2:4), view(A, 2, 6:-1:1), view(A, 3, 1:2:5),        # rows
            view(A, :, 3), view(A, 2:5, 3), view(A, 6:-1:2, 4), view(A, 1:0, 2),          # columns
            view(A, 1:2:7, 2), view(A, 2:2:6, 2), view(A, 7:-2:1, 2),                     # stepped columns
            view(A, 1:2:7, 1:3),                                                          # no run form
            reshape(view(A, :, 2:3), 14), reshape(view(A, :, 1:4), 14, 2), reshape(view(v, 8:28), 7, 3),
            view(v, 5:20), view(v, 1:3:40), view(v, 40:-3:1), view(v, 2:3:41), view(v, 9:9),
            P.PtrMatrix(pointer(A, 9), 3, 2, 7), P.PtrVector(pointer(A, 10), 5), P.PtrMatrix(pointer(A, 1), 7, 6, 7),
        ]
        exact = 0; hits = 0
        for a in ops, b in ops
            truth = OverlapOracle.shares((A, B), a, b)
            got = P._overlap(a, b)
            @test got == P._overlap(b, a)
            @test !got || truth                       # never reports an overlap that is not there
            if !isempty(a) && !isempty(b)
                oka, _, _, _, La = P._runs(a); okb, _, _, _, Lb = P._runs(b)
                if oka && okb && (La == Lb || iszero(La) || iszero(Lb))
                    exact += 1; hits += truth
                    @test got == truth                # exact when the run spacings agree
                end
            else
                @test !got
            end
        end
        @test exact > 500 && 100 < hits < exact       # the exact branch saw both answers many times
    end
    # Operands with no address form are never compared.
    @test !P._overlap(A', A)
    @test !P._overlap(view(A, [1, 2], :), A)
    @test !P._overlap(1:3, [1, 2, 3])
    # Different element types over one buffer are compared by address.
    u = zeros(UInt8, 64); f = reinterpret(Float64, u)
    GC.@preserve u begin
        w = unsafe_wrap(Array, Ptr{Float64}(pointer(u)), 8)
        @test P._overlap(view(u, 9:16), view(w, 2:2))
        @test !P._overlap(view(u, 9:16), view(w, 3:3))
        @test !P._overlap(f, u)                       # a reinterpreted array is not compared
    end
end

@testitem "overlap: _aliased is exact for strided pairs" begin
    using PureBLAS
    P = PureBLAS
    x = zeros(8); A = zeros(4, 4)
    @test Base.mightalias(view(x, 1:2:7), view(x, 2:2:8))
    @test !P._aliased(view(x, 1:2:7), view(x, 2:2:8))
    @test P._aliased(view(x, 1:2:7), view(x, 3:2:7))
    @test P._aliased(A', A)                           # not strided: Base's conservative answer
    @test !P._aliased(x, A)
    GC.@preserve A @test !P._aliased(P.PtrMatrix(pointer(A), 4, 4, 4), A)
end

@testitem "overlap: BLAS-1 entries" begin
    using PureBLAS, ForwardDiff
    msg = "overlaps input"
    for T in (Float64, ComplexF64, ForwardDiff.Dual{Nothing, Float64, 1})
        x = T.(collect(1.0:8.0))
        x0 = copy(x)
        # the same vector is defined for an elementwise operation
        PureBLAS.axpy!(x, T(2), x); @test x == 3 .* x0
        PureBLAS.blascopy!(x, x); @test x == 3 .* x0
        PureBLAS.swap!(x, x); @test x == 3 .* x0
        copyto!(x, x0)
        # partial overlap
        @test_throws msg PureBLAS.axpy!(view(x, 1:5), T(1), view(x, 2:6))
        @test_throws ArgumentError PureBLAS.blascopy!(view(x, 2:6), view(x, 1:5))
        @test_throws msg PureBLAS.swap!(view(x, 1:5), view(x, 4:8))
        @test_throws msg PureBLAS.axpy!(view(x, 1:4), T(1), view(x, 4:-1:1))    # same elements, reversed
        @test_throws msg PureBLAS.axpy!(view(x, 5:-1:2), T(1), view(x, 1:4))
        @test x == x0                                                          # thrown before any write
        # neighbors, interleaved steps, reversed neighbors, empty
        PureBLAS.axpy!(view(x, 1:4), T(1), view(x, 5:8)); @test x[1:4] == x0[1:4] .+ x0[5:8]
        copyto!(x, x0)
        PureBLAS.axpy!(view(x, 1:2:7), T(1), view(x, 2:2:8)); @test x[1:2:7] == x0[1:2:7] .+ x0[2:2:8]
        copyto!(x, x0)
        PureBLAS.axpy!(view(x, 1:4), T(1), view(x, 8:-1:5)); @test x[1:4] == x0[1:4] .+ x0[8:-1:5]
        copyto!(x, x0)
        PureBLAS.axpy!(view(x, 3:2), T(1), view(x, 3:2)); PureBLAS.axpy!(view(x, 1:0), T(1), view(x, 4:3))
        @test x == x0
    end
end

@testitem "overlap: BLAS-2 entries" begin
    using PureBLAS, LinearAlgebra
    msg = "overlaps input"
    n = 6
    M = rand(2n, n) .+ 1; M0 = copy(M)
    A = view(M, 1:n, :); x = rand(n); y = rand(n)
    @test_throws msg PureBLAS.gemv!(x, A, x)
    @test_throws msg PureBLAS.gemv!(view(M, 1:n, 2), A, x)                    # y is a column of A
    @test_throws msg PureBLAS.gemv!(view(M, 3, :), A, x)                      # y is a row of A
    @test_throws msg PureBLAS.gemv!(view(M, 4:(n + 3), 1), A, x)              # partial
    @test_throws msg PureBLAS.ger!(1.0, view(M, 2, :), y, A)
    @test_throws msg PureBLAS.ger!(1.0, x, view(M, 1:n, n), A)
    @test_throws msg PureBLAS.symv!(view(M, 1:n, 1), A, x; uplo = 'L')
    @test_throws msg PureBLAS.hemv!(view(M, 1:n, n), A, x; uplo = 'U')
    @test_throws msg PureBLAS.trmv!(A, view(M, 1:n, 1); uplo = 'L')
    @test_throws msg PureBLAS.trsv!(A, view(M, 1:n, n); uplo = 'U')
    @test M == M0
    # neighbors: y in the row block below A, x a row of that block
    yv = view(M, (n + 1):(2n), 1); xv = view(M, n + 1, 2:n); Av = view(M, 1:n, 2:n)
    PureBLAS.gemv!(yv, Av, xv)
    @test yv ≈ M0[1:n, 2:n] * M0[n + 1, 2:n]
    copyto!(M, M0)
    # packed and band storage
    ap = rand(21); xp = rand(6)
    @test_throws msg PureBLAS.spmv!(view(ap, 1:6), ap, xp)
    @test_throws msg PureBLAS.tpsv!(ap, view(ap, 16:21))
    @test_throws msg PureBLAS.spr!(1.0, view(ap, 2:7), ap)
    ap2 = rand(27) .+ 1; ap0 = copy(ap2)
    PureBLAS.tpmv!(ap2, view(ap2, 22:27))                                     # x lies past the n(n+1)/2 packed elements
    @test ap2[1:21] == ap0[1:21]
    AB = rand(3, 6) .+ 1
    @test_throws msg PureBLAS.sbmv!(view(AB, 3, :), AB, xp; uplo = 'U')        # y is the diagonal row
    @test_throws msg PureBLAS.gbmv!(view(AB, 2, :), AB, xp, 6, 1, 1)
    @test_throws msg PureBLAS.tbsv!(AB, view(AB, 2, :); uplo = 'L')
    # empty operands never throw
    E = zeros(0, 0); e = zeros(0)
    PureBLAS.gemv!(e, E, e); PureBLAS.trsv!(E, e); PureBLAS.ger!(1.0, e, e, E)
    @test isempty(e)
end

@testitem "overlap: BLAS-3 entries" begin
    using PureBLAS, LinearAlgebra
    msg = "overlaps input"
    n = 8
    M = rand(2n, 2n) .+ 1; M0 = copy(M); B = rand(n, n); B0 = copy(B)
    top = view(M, 1:n, 1:n); bot = view(M, (n + 1):(2n), 1:n); right = view(M, 1:n, (n + 1):(2n))
    Sq = rand(n, n) + n * I; Sq0 = copy(Sq)
    # exact and partial overlap, and reversed views of the same block
    @test_throws msg PureBLAS.gemm!(Sq, Sq, B)
    @test_throws msg PureBLAS.gemm!(Sq, B, Sq)
    @test_throws msg PureBLAS.gemm!(top, view(M, 3:(n + 2), 1:n), B)
    @test_throws msg PureBLAS.gemm!(top, B, view(M, 1:n, 5:(n + 4)))
    @test_throws msg PureBLAS.gemm!(top, view(M, n:-1:1, 1:n), B)
    @test_throws msg PureBLAS.symm!(Sq, B, Sq)
    @test_throws msg PureBLAS.hemm!(Sq, Sq, B)
    @test_throws msg PureBLAS.syrk!(Sq, Sq)
    @test_throws msg PureBLAS.herk!(Sq, Sq)
    @test_throws msg PureBLAS.syr2k!(Sq, B, Sq)
    @test_throws msg PureBLAS.her2k!(Sq, Sq, B)
    @test_throws msg PureBLAS.trmm!(Sq, Sq)
    @test_throws msg PureBLAS.trsm!(Sq, Sq)
    @test_throws msg PureBLAS.trsm!(view(M, 2:(n + 1), 1:n), top; uplo = 'L')
    @test_throws msg PureBLAS.potrs!(Sq, Sq)                                  # through trsm!
    @test M == M0 && Sq == Sq0 && B == B0
    # neighboring row blocks and neighboring column blocks of one parent
    PureBLAS.gemm!(top, bot, B); @test top ≈ M0[(n + 1):(2n), 1:n] * B0
    copyto!(M, M0)
    PureBLAS.gemm!(top, B, right); @test top ≈ B0 * M0[1:n, (n + 1):(2n)]
    copyto!(M, M0)
    PureBLAS.gemm!(top, view(M, (2n):-1:(n + 1), 1:n), B); @test top ≈ M0[(2n):-1:(n + 1), 1:n] * B0
    copyto!(M, M0)
    PureBLAS.trsm!(bot, Sq; side = 'R', uplo = 'U'); @test bot ≈ M0[(n + 1):(2n), 1:n] / UpperTriangular(Sq0)
    copyto!(M, M0)
    PureBLAS.syrk!(top, bot; uplo = 'L')
    @test tril(top) ≈ tril(M0[(n + 1):(2n), 1:n] * M0[(n + 1):(2n), 1:n]')
    copyto!(M, M0)
    # an operand in the triangle that the routine does not reference is allowed
    Tu = view(M, 1:n, 2:(n + 1))                     # its strict lower triangle holds M[i, j+1], i > j
    Bl = view(M, n:n, 1:n)                           # row n of M: M[n, 2:n] lies below Tu's diagonal
    ref = M0[n:n, 1:n] * UpperTriangular(M0[1:n, 2:(n + 1)])
    PureBLAS.trmm!(Bl, Tu; side = 'R', uplo = 'U'); @test Bl ≈ ref
    copyto!(M, M0)
    # alpha zero: the inputs are not referenced
    C = copy(Sq0); PureBLAS.gemm!(C, C, C; alpha = 0.0, beta = 2.0); @test C ≈ 2 .* Sq0
    C = copy(Sq0); PureBLAS.trmm!(C, C; alpha = 0.0); @test iszero(C)
    # empty operands never throw
    Z = zeros(n, 0)
    PureBLAS.gemm!(top, view(M, 1:n, 1:0), zeros(0, n); beta = 1.0); @test M == M0
    PureBLAS.gemm!(Z, Sq, Z); PureBLAS.trsm!(view(Sq, :, 1:0), Sq); PureBLAS.syrk!(zeros(0, 0), zeros(0, 3))
    @test Sq == Sq0
    # a pointer-backed operand keeps reference BLAS behavior: no throw
    W = copy(Sq0)
    GC.@preserve W begin
        Pw = PureBLAS.PtrMatrix(pointer(W), n, n, n)
        @test PureBLAS.trmm!(Pw, Pw; uplo = 'U') === Pw
    end
end

@testitem "overlap: the checks do not allocate" begin
    using PureBLAS, LinearAlgebra
    n = 8
    M = rand(2n, 2n) .+ 1; x = rand(2n); Sq = rand(n, n) + n * I; B = rand(n, n)
    top = view(M, 1:n, 1:n); bot = view(M, (n + 1):(2n), 1:n)
    a1(y, x) = @allocated PureBLAS.axpy!(y, 0.5, x)
    a2(y, A, x) = @allocated PureBLAS.gemv!(y, A, x)
    a3(C, A, B) = @allocated PureBLAS.gemm!(C, A, B)
    a4(B, A) = @allocated PureBLAS.trsm!(B, A)
    a5(C, A) = @allocated PureBLAS.syrk!(C, A; uplo = 'L')
    a6(A, x) = @allocated PureBLAS.trsv!(A, x)
    a7(a, b) = @allocated PureBLAS._overlap(a, b)
    runs = (
        () -> a1(view(x, 1:n), view(x, (n + 1):(2n))), () -> a1(x, x),
        () -> a2(view(M, 1:n, 2n), top, view(x, 1:n)), () -> a3(top, bot, B), () -> a3(B, Sq, Sq),
        () -> a4(bot, Sq), () -> a5(top, bot), () -> a6(Sq, view(M, 1:n, 2n)), () -> a7(top, bot),
    )
    foreach(f -> f(), runs)                          # compile, and let the arena reach its size
    foreach(f -> f(), runs)
    for f in runs
        @test iszero(f())
    end
end
