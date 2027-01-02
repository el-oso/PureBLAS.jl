# Non-unit increments: the kernel indexes both vectors contiguously.
@testitem "SME detection is consistent" begin
    using PureBLAS
    const P = PureBLAS
    # `_SME_F64` gates the Float64 path and must imply a usable tile geometry. A machine that
    # reports the feature but no vector length would otherwise derive a zero-sized tile.
    if P._SME_F64
        @test P._SME_LANES > 0
        @test P._SME_MR == 2 * P._SME_L
        @test P._SME_NR == 2 * P._SME_L
        @test P._SME_MIN >= P._SME_MR
    else
        # Geometry still has to be well formed so the IR strings build on machines without SME.
        @test P._SME_L == 8
    end
end

@testitem "SME block sizes obey their derivation" begin
    using PureBLAS
    const P = PureBLAS
    for (m, n, k) in ((2048, 2048, 2048), (512, 512, 512), (100, 37, 53), (4096, 4096, 4096))
        MC, NC, KC = P._sme_blocks(m, n, k)
        @test 0 < MC <= max(m, P._SME_MR)
        @test 0 < NC
        @test 0 < KC <= k
        # MC, like KC below, is tile-aligned ONLY when it is a genuine split: a single block takes the
        # true m and the kernel predicates its last row tile, so m=100 here must NOT be rounded to 96.
        @test MC == m || MC % P._SME_MR == 0
        # KC is lane-aligned ONLY when it is a genuine split. A single block takes the true k, and
        # rounding it there would turn any `k % _SME_L != 0` into two blocks — a second pack, a
        # second pass over C, and every ragged edge tile again. The pack zero-fills `kce` to `kpad`,
        # so an unrounded single block is exact; k=53 here is the case that must NOT be rounded.
        @test KC == k || KC % P._SME_L == 0
        # NC spans n so A is packed exactly once -- the reason this path beats the SIMD blocking.
        @test NC >= n
        # The packed B panel stays inside the budget that bounds C re-streaming.
        @test KC * NC * sizeof(Float64) <= P._SME_PANEL_BUDGET + KC * P._SME_NR * sizeof(Float64)
    end
end

@testitem "SME kernel table is published whole" begin
    using PureBLAS
    const P = PureBLAS
    @test length(P._SME_K) == length(P._SME_KIR) == length(P._SME_KF32)
    # A route is open exactly when every kernel of its precision has an address: a call through a
    # null entry of the table is a jump to address zero.
    for (f32, entry) in ((false, P._SME_ENTRY), (true, P._SME_ENTRY32))
        ks = [P._SME_K[i] for i in eachindex(P._SME_K) if P._SME_KF32[i] == f32]
        if entry[] === C_NULL
            @test all(==(C_NULL), ks)
        else
            @test !isempty(ks) && all(!=(C_NULL), ks) && allunique(ks)
        end
    end
    # The call counter is exact under concurrent updates.
    c = P._SmeCount(0)
    @sync for _ in 1:4
        Threads.@spawn for _ in 1:10_000
            P._sme_count!(c)
        end
    end
    @test c[] == 40_000
    c[] = 0
    @test iszero(c[])
end

@testitem "SME kernels call only LLVM intrinsics" begin
    using PureBLAS
    const P = PureBLAS
    # What a kernel's IR holds that is not its own code: every callee that is not an `@llvm.`
    # intrinsic or a function the IR defines (a runtime function, an external symbol, a call through
    # a value), every declaration of a symbol that is no intrinsic, and every instruction of an
    # inline assembly block that leaves the block (a call, a return, a trap, or a branch to anything
    # but a local numeric label). An empty answer for every kernel means that a call through
    # `_SME_K` runs no code that could allocate, take a lock or throw.
    function foreign(ir)
        own = Set(m[1] for m in eachmatch(r"^\s*define\b[^@\n]*@([\w.$]+)\("m, ir))
        bad = String[]
        for ln in eachline(IOBuffer(ir))
            asm = match(r"\bcall\b[^\x22@%]*\basm\b[^\x22]*\x22([^\x22]*)\x22", ln)
            if !isnothing(asm)
                for ins in split(asm[1], "\\0A")
                    occursin(r"^\s*(b|cb|tb|ret|er|svc|hvc|smc|udf)", ins) || continue
                    occursin(r"^\s*(b|b\.\w+|cbn?z|tbn?z)\s(.*,\s*)?\d+[bf]\s*$", ins) ||
                        push!(bad, String(strip(ins)))
                end
                continue
            end
            code = replace(first(split(ln, ';'; limit = 2)), r"target\(\x22[^\x22]*\x22\)" => "T")
            d = match(r"^\s*declare\b[^@]*@([\w.$]+)", code)
            isnothing(d) || startswith(d[1], "llvm.") || push!(bad, String(strip(ln)))
            occursin(r"\b(invoke|callbr|asm)\b", code) && push!(bad, String(strip(ln)))
            for c in eachmatch(r"\bcall\b([^@%(]*)([@%][\w.$]*)?", code)
                callee = c[2]
                ok = !isnothing(callee) && startswith(callee, "@") &&
                    (startswith(callee, "@llvm.") || callee[2:end] in own)
                ok || push!(bad, String(strip(ln)))
            end
        end
        return bad
    end
    @test !isempty(P._SME_KIR)
    @test all(ir -> occursin(r"^\s*define\b[^@\n]*@entry\("m, ir), P._SME_KIR)
    for ir in P._SME_KIR
        bad = foreign(ir)
        isempty(bad) || foreach(println, bad)
        @test isempty(bad)
        # The kernel with its address function appended, as it is compiled.
        @test isempty(foreign(ir * P._SME_GETADDR))
    end
    # Negative controls: each of these must be reported.
    body(call) = "define void @entry(ptr %p) {\n  " * call * "\n  ret void\n}\n"
    @test isempty(foreign("declare void @llvm.aarch64.sme.zero(i32)\n" * body("call void @llvm.aarch64.sme.zero(i32 255)")))
    @test isempty(foreign("define void @helper() {\n  ret void\n}\n" * body("tail call void @helper()")))
    @test length(foreign("declare ptr @ijl_gc_small_alloc(ptr, i32, i32, i64)\n" * body("%o = call ptr @ijl_gc_small_alloc(ptr %p, i32 0, i32 16, i64 0)"))) == 2
    @test length(foreign(body("call void @malloc(i64 8)"))) == 1
    @test length(foreign(body("call void %p()"))) == 1
    @test length(foreign(body("call <vscale x 2 x double> %p(ptr %p)"))) == 1
    @test isempty(foreign(body("%pn = call target(\"aarch64.svcount\") @llvm.aarch64.sve.ptrue.c64()")))
    @test length(foreign(body("%pn = call target(\"aarch64.svcount\") @other()"))) == 1
    asm(text) = body("call void asm sideeffect \"" * text * "\", \"r,~{x9}\"(ptr %p)")
    @test isempty(foreign(asm("mov x9, #0\\0A1:\\0Aadd x9, x9, #8\\0Acmp x9, \$0\\0Ab.lt 1b\\0Acbnz x9, 2f\\0A2:")))
    @test length(foreign(asm("mov x9, #0\\0Abl _malloc"))) == 1
    @test length(foreign(asm("blr \$0"))) == 1
    @test length(foreign(asm("b _jl_gc_collect"))) == 1
    @test length(foreign(asm("cbz x9, _exit\\0Aret\\0Asvc #0x80"))) == 3
    @test length(foreign(body("invoke void @llvm.donothing() to label %a unwind label %b"))) == 1
end

@testitem "SME gemm! matches the oracle on ragged shapes" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        # Sizes deliberately off the tile so the zero-filled panel edges and the predicated edge
        # tiles are exercised, not just the straight-through one. beta == 0 takes the overwrite
        # path, which writes C directly instead of zeroing it first.
        @testset "m=$m n=$n k=$k alpha=$al beta=$be" for (m, n, k) in (
                    (64, 64, 64), (65, 67, 69), (100, 37, 53), (129, 130, 131), (300, 200, 150),
                ),
                (al, be) in ((1.0, 0.0), (1.0, 1.0), (-2.5, 0.75), (0.0, 2.0), (3.0, -1.0))
            A = randn(m, k); B = randn(k, n); C0 = randn(m, n)
            C = copy(C0)
            PureBLAS.gemm!(C, A, B; alpha = al, beta = be)
            want = be .* C0 .+ al .* (A * B)
            @test C ≈ want rtol = 1.0e-12
        end
    end
end

@testitem "SME path is allocation-free at steady state" begin
    using PureBLAS
    const P = PureBLAS
    if !P._SME_F64 || P._SME_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        n = max(128, P._SME_MIN)
        A = rand(n, n); B = rand(n, n); C = zeros(n, n)
        f!(C, A, B) = PureBLAS.gemm!(C, A, B; alpha = 1.0, beta = 0.0)
        f!(C, A, B)                       # first call grows the workspace
        @test (@allocated f!(C, A, B)) == 0
    end
end

@testitem "SME eligibility declines what it cannot handle" begin
    using PureBLAS
    const P = PureBLAS
    # THE POSITIVE CASES NEED THE HARDWARE. Off SME, `_SME_F64` is a compile-time false and every
    # predicate here correctly answers `false`, so `@test elig(...)` asserts the opposite of what
    # the machine can do. The negative cases would still hold, but they prove nothing once the
    # guard they are meant to exercise has already short-circuited.
    if !P._SME_F64
        @test_skip "no SME F64 on this machine ($(Sys.ARCH))"
    else
        n = max(128, P._SME_MIN)
        C = zeros(n, n); A = rand(n, n); B = rand(n, n)
        elig(tA, tB, cA, cB) = P._sme_eligible(Float64, n, n, n, tA, tB, cA, cB, C, A, B)
        # Transposed operands ARE handled: the packers read either orientation, which is what lets the
        # triangular and symmetric routines reach this path at all -- `_rank_k` always issues one
        # transposed operand, and symm issues `(false, tr)`.
        @test elig(true, false, false, false)
        @test elig(false, true, false, false)
        @test elig(true, true, false, false)
        # Conjugation is not: the kernel is real Float64, so a conjugated operand must fall through to
        # the SIMD path rather than produce a wrong answer.
        @test !elig(false, false, true, false)
        @test !elig(false, false, false, true)
        # FLOAT32 HAS ITS OWN ROUTE, with its own feature gate, its own tile floor and its own entry
        # pointer, so the predicate admits it on its own terms instead of falling through. `n` here
        # is a multiple of both register tiles and above both floors.
        f32(cA, cB, nn) = P._sme_eligible(
            Float32, nn, nn, nn, false, false, cA, cB,
            zeros(Float32, nn, nn), rand(Float32, nn, nn), rand(Float32, nn, nn)
        )
        if P._SME_F32 && P._SME_ENTRY32[] !== C_NULL
            @test f32(false, false, n)
            # Conjugation is declined at BOTH precisions: these kernels are real.
            @test !f32(true, false, n)
            @test !f32(false, true, n)
            # THE TWO FLOORS ARE NOT THE SAME FLOOR. A 32-bit register tile is twice as wide, so half
            # the extents that divide the 64-bit tile leave the 32-bit one ragged -- and a ragged
            # Float32 shape must clear a higher floor. At `_SME_MR32 + _SME_MR` the Float64 predicate
            # takes its tile-exact path while Float32 declines, which is what makes borrowing either
            # precision's guard for the other a wrong answer.
            sq = P._SME_MR32 + P._SME_MR
            @test P._sme_tile_ok(sq, sq)
            @test !f32(false, false, sq)
        else
            @test !f32(false, false, n)
        end
        # Below the crossover the packed panels do not pay for themselves. The crossover is
        # `_SME_MIN_EXACT` for EVERY operand, ragged or not: a ragged block is one macrokernel call
        # whose edge tiles are predicated, so it no longer pays a prologue per edge tile and no
        # longer needs a higher floor. Measured at the sizes that separates — n=40
        # loses 0.81x and stays out, n=50 wins 1.25x and comes in.
        small = P._SME_MIN_EXACT - 1
        @test !P._sme_eligible(
            Float64, small, small, small, false, false, false, false,
            zeros(small, small), rand(small, small), rand(small, small)
        )
        # A shape too NARROW for the tile geometry is still declined however large its other side:
        # `min >= 2*_SME_MR` is a geometry bound, not a crossover, and padding does not lift it.
        @test !P._sme_eligible(
            Float64, 8, 4096, 4096, false, false, false, false,
            zeros(8, 4096), rand(8, 4096), rand(4096, 4096)
        )
    end
end

@testitem "SME computes every transpose combination correctly" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_ENTRY[] === C_NULL
        @test_skip "no SME F64 on this machine"
    else
        # Ragged as well as square: the predicated edge tiles handle the m/n/k remainders, and a shape
        # that divides the block sizes exercises none of it.
        for (m, n, k) in ((300, 300, 300), (257, 193, 129), (512, 128, 320), (129, 512, 97))
            for ta in ('N', 'T'), tb in ('N', 'T')
                A = ta == 'N' ? randn(m, k) : randn(k, m)
                B = tb == 'N' ? randn(k, n) : randn(n, k)
                C = zeros(m, n)
                P.gemm!(C, A, B; transA = ta, transB = tb, alpha = 1.0, beta = 0.0)
                R = (ta == 'N' ? A : transpose(A)) * (tb == 'N' ? B : transpose(B))
                @test maximum(abs, C .- R) / maximum(abs, R) < 1.0e-13
                # alpha == -1 subtracts in the kernel: the same bits as the product, negated.
                D = fill(NaN, m, n)
                P.gemm!(D, A, B; transA = ta, transB = tb, alpha = -1.0, beta = 0.0)
                @test D == -C
                C0 = randn(m, n); D = copy(C0)
                P.gemm!(D, A, B; transA = ta, transB = tb, alpha = -1.0, beta = 1.0)
                @test maximum(abs, D .- (C0 .- R)) / maximum(abs, R) < 1.0e-13
            end
        end
    end
end

@testitem "SME does not disturb Mode 2 differentiability" begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    const P = PureBLAS
    # Mode 2 differentiates by running `Dual` through the real kernels as an interleaved pair,
    # not through a reverse rule. The SME path is Float64-only, so `Dual` operands must keep
    # taking the generic path -- at a size where Float64 WOULD be routed to SME, to catch a
    # future eligibility test that forgets to check the element type.
    n = max(96, P._SME_MIN + 16)
    A0 = randn(n, n); B0 = randn(n, n)
    @test !P._sme_eligible(
        eltype(ForwardDiff.Dual{Nothing, Float64, 1}[]), n, n, n,
        false, false, false, false, A0, A0, B0
    ) skip = false

    # d/dt tr(A(t) * B) at t = 0 with A(t) = A0 + t*E is tr(E * B), computed independently.
    E = randn(n, n)
    f(t) = begin
        A = A0 .+ t .* E
        C = zeros(typeof(t), n, n)
        PureBLAS.gemm!(C, A, Matrix{typeof(t)}(B0); alpha = one(t), beta = zero(t))
        tr(C)
    end
    got = ForwardDiff.derivative(f, 0.0)
    want = tr(E * B0)
    @test got ≈ want rtol = 1.0e-10

    # And the value at t = 0 still matches the Float64 product, which DOES take the SME path.
    C64 = zeros(n, n)
    PureBLAS.gemm!(C64, A0, B0; alpha = 1.0, beta = 0.0)
    @test tr(C64) ≈ tr(A0 * B0) rtol = 1.0e-12
end

@testitem "SME gemv: eligibility declines what it cannot handle" begin
    using PureBLAS
    const P = PureBLAS
    # THE POSITIVE CASES NEED THE HARDWARE. Off SME, `_SME_F64` is a compile-time false and every
    # predicate here correctly answers `false`, so `@test elig(...)` asserts the opposite of what
    # the machine can do. The negative cases would still hold, but they prove nothing once the
    # guard they are meant to exercise has already short-circuited.
    if !P._SME_F64
        @test_skip "no SME F64 on this machine ($(Sys.ARCH))"
    else
        m = 4 * P._SME_GEMV_BLK; n = max(64, P._SME_GEMV_MINWORK ÷ m + 1)
        A = rand(m, n); x = rand(n); y = zeros(m)
        el(mm, nn, tr, cj, b) = P._sme_gemv_eligible(Float64, mm, nn, tr, cj, A, x, y, 1, 1, b)
        @test el(m, n, false, false, 0.0)
        # Transposed and conjugated forms read A the other way; the kernel streams columns only.
        @test !el(m, n, true, false, 0.0)
        @test !el(m, n, false, true, 0.0)
        # Float32 and complex share no kernel with this path.
        @test !P._sme_gemv_eligible(
            Float32, m, n, false, false,
            rand(Float32, m, n), rand(Float32, n), zeros(Float32, m), 1, 1, 0.0
        )
        # Non-unit increments: the kernel indexes both vectors contiguously.
        @test !P._sme_gemv_eligible(Float64, m, n, false, false, A, x, y, 2, 1, 0.0)
        @test !P._sme_gemv_eligible(Float64, m, n, false, false, A, x, y, 1, 2, 0.0)
        # Below the work floor the ZA fill and readback are not amortized.
        @test !el(P._SME_GEMV_BLK, 1, false, false, 0.0)
        # A row count that is not a whole number of blocks is admitted for EITHER beta. Store mode
        # finishes with an overlapping block, which recomputes shared rows and is sound only because
        # it writes them; accumulate mode finishes with a scalar pass that adds each leftover row once.
        # Requiring beta == 0 here used to cost 4-7x on `y += A*x` at a ragged m — see the predicate.
        mr = m + 1
        @test P._sme_gemv_eligible(Float64, mr, n, false, false, A, x, y, 1, 1, 0.0)
        @test P._sme_gemv_eligible(Float64, mr, n, false, false, A, x, y, 1, 1, 1.0)
    end
end

@testitem "SME gemv matches the reference over shapes, alphas and betas" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_GEMV_ENTRY[] === C_NULL
        @test_skip "no SME F64 on this machine"
    else
        # Row counts on both sides of the block boundary, since the tail is a separate path, and a
        # beta that is not a power of two so an alpha/beta placement difference cannot hide.
        for m in (256, 257, 300, 512, 1000), n in (32, 64, 257)
            for (al, be) in ((1.0, 0.0), (0.75, 0.0), (0.75, 1.0), (2.5, -0.3), (0.0, 0.5))
                A = randn(m, n); x = randn(n); y0 = randn(m)
                want = al .* (A * x) .+ be .* y0
                y = copy(y0); P.gemv!(y, A, x; alpha = al, beta = be)
                @test maximum(abs, y .- want) / max(1.0e-300, maximum(abs, want)) < 1.0e-12
            end
        end
    end
end

@testitem "SME gemv is allocation-free at steady state" begin
    using PureBLAS
    const P = PureBLAS
    # Through a function barrier, per req#10: at module scope the operands are `Any`-typed and the
    # first compile of the call site caches a method instance no real caller pays for.
    steady(f, args...; kw...) = (f(args...; kw...); @allocated f(args...; kw...))
    A = randn(1024, 1024); x = randn(1024); y = zeros(1024)
    @test steady(P.gemv!, y, A, x; alpha = 1.0, beta = 0.0) == 0
    @test steady(P.gemv!, y, A, x; alpha = 0.75, beta = 1.0) == 0
end

@testitem "SME IR adapts to the streaming vector length" begin
    using PureBLAS
    const P = PureBLAS
    # Runs on EVERY machine, SME or not: the generators are pure string building and the geometry is
    # an argument. This is the only check of the 256- and 1024-bit shapes that needs no such
    # hardware, and it is where a hardcoded offset shows up -- the gemv IR carried the 8-lane
    # geometry as literals (`32*g`, `8*k`) while the gemm IR interpolated it, so a machine with a
    # different vector length would have addressed half the stride and returned wrong numbers.
    for L in (4, 8, 16)
        ngmax = 2L                      # ZA holds 8L vectors; a vgx4 group index is reduced mod 2L
        ir = P._gemv_ir(ngmax, true, L)
        # Last group's column pointer and last readback slot must both scale with L.
        @test occursin("i64 $(4L * (ngmax - 1))", ir)
        @test occursin("i64 $(4L * (ngmax - 1) + 3L)", ir)
        # One group per `fmla`, addressed consecutively from zero — NOT strided by four, which is
        # the wrap this bound exists to prevent.
        for g in 0:(ngmax - 1)
            @test occursin("fmla.single.vg1x4.nxv2f64(i32 $g,", ir)
        end
        # A group count above what ZA can address must be refused, not silently aliased.
        @test_throws ArgumentError P._gemv_ir(2 * ngmax, true, L)
    end
    # The ladder itself is derived, not a literal list.
    @test P._SME_GEMV_NGMAX == 2 * P._SME_L
    @test P._SME_GEMV_BLK == 4 * P._SME_L
    @test all(<=(P._SME_GEMV_NGMAX), P._SME_GEMV_NGS)
    @test P._SME_GEMV_NGMAX in P._SME_GEMV_NGS
end

@testitem "SME self-test runs and can fail" begin
    using PureBLAS
    const P = PureBLAS
    if !P._SME_F64 || P._SME_ENTRY[] === C_NULL
        @test_skip "no SME F64 on this machine"
    else
        # `_sme_init!` runs this before publishing the pointers; a kernel that builds is not a
        # kernel that is correct, and a wrong geometry produces numbers rather than an exception.
        @test P._sme_selftest() < 1.0e-12
        # POSITIVE CONTROL: the comparison must be able to see a row permutation, which is what
        # asymmetric `i + 1000j` data is for. Symmetric data hides it entirely.
        m = P._SME_GEMV_BLK * 3; n = 7
        A = [i + 1000.0 * j for i in 1:m, j in 1:n]; x = [1.0 + 0.25j for j in 1:n]
        want = A * x
        swapped = copy(want); swapped[1], swapped[2] = swapped[2], swapped[1]
        @test maximum(abs, swapped .- want) / maximum(abs, want) > 1.0e-12
    end
end

# A ROUTE WITH NO WITNESS CANNOT BE A/B'd. A predicate that silently declines and a kernel that is
# genuinely no faster produce the same null result, so a timing comparison over the gemv path means
# nothing without a counter that says the coprocessor ran. `_SME_CALLS` does NOT serve: it is bumped
# only inside `_gemm_sme!`, and asking it about a gemv answers zero whatever happens.
#
# The negative case is the control, and it is the half that matters. A witness that fires for
# everything is worthless evidence, and one that fires for nothing reads exactly like a route that
# is never taken — which is how the missing counter cost a day of trmv measurement.
@testitem "SME gemv carries its own execution witness" tags = [:checks] begin
    using PureBLAS
    P = PureBLAS
    if !P._SME_F64
        @test P._SME_GEMV_CALLS[] == 0                 # off SME the kernel does not exist to run
    else
        n = 1024
        A = randn(n, n); x = randn(n); y = zeros(n)
        P.gemv!(y, A, x)                               # warm, and prove the route is reachable
        b = P._SME_GEMV_CALLS[]
        P.gemv!(y, A, x)
        @test P._SME_GEMV_CALLS[] == b + 1             # POSITIVE: an eligible shape bumps it once

        # NEGATIVE control: transposed is outside `_sme_gemv_eligible` (the kernel reads columns of
        # A directly), so the counter must NOT move. Without this the positive case above would
        # still pass if the counter were bumped unconditionally somewhere upstream.
        At = collect(transpose(A))
        P.gemv!(y, At, x; trans = 'T')
        b2 = P._SME_GEMV_CALLS[]
        P.gemv!(y, At, x; trans = 'T')
        @test P._SME_GEMV_CALLS[] == b2                # NEGATIVE: an ineligible shape does not

        # And the witness agrees with the predicate rather than being a second opinion.
        @test P._sme_gemv_eligible(Float64, n, n, false, false, A, x, y, 1, 1, 0.0)
        @test !P._sme_gemv_eligible(Float64, n, n, true, false, At, x, y, 1, 1, 0.0)
    end
end

@testitem "Transposed trsv takes the blocked path where the matrix unit runs its product" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    steady(f, args...; kw...) = (f(args...; kw...); @allocated f(args...; kw...))
    for n in (P._TRSVT_SME_MIN - 1, P._TRSVT_SME_MIN, P._TRSVT_SME_MIN + 61), ul in ('U', 'L'), dg in ('N', 'U')
        M = randn(n, n) ./ n
        for i in 1:n
            M[i, i] = 2.0
        end
        A = ul == 'U' ? triu(M) : tril(M)
        T = dg == 'U' ? (ul == 'U' ? UnitUpperTriangular(A) : UnitLowerTriangular(A)) :
            (ul == 'U' ? UpperTriangular(A) : LowerTriangular(A))
        b = randn(n)
        x = copy(b)
        calls = P._SME_GEMVT_CALLS[]
        P.trsv!(A, x; uplo = ul, trans = 'T', diag = dg)
        @test norm(transpose(T) * x - b) <= 1.0e-12 * norm(b)
        # The matrix unit runs exactly at and above the floor, and only where it exists.
        @test (P._SME_GEMVT_CALLS[] > calls) == (P._SME_F64 && n >= P._TRSVT_SME_MIN)
        @test steady(P.trsv!, A, x; uplo = ul, trans = 'T', diag = dg) == 0
        xf = Float32.(b)
        calls = P._SME_GEMVT_CALLS[]
        P.trsv!(Float32.(A), xf; uplo = ul, trans = 'T', diag = dg)
        @test P._SME_GEMVT_CALLS[] == calls          # Float32 never reaches the Float64 kernel
    end
end

# ── Float32 route ──────────────────────────────────────────────────────────────────────────────
@testitem "SME Float32 geometry follows the detected lane count" begin
    using PureBLAS
    const P = PureBLAS
    # ZA is `svl` x `svl` BYTES, so a 32-bit tile is twice the dimension of a 64-bit one on the
    # same hardware and the register tile is twice as wide in each direction.
    @test P._SME_MR32 == 2 * P._SME_L32
    @test P._SME_NR32 == 2 * P._SME_L32
    if P._SME_F32
        @test P._SME_LANES_F32 > 0
        @test P._SME_LANES_F32 == 2 * P._SME_LANES
        @test P._SME_L32 == 2 * P._SME_L
        # The floor is a multiple of the register tile, not a Float32 literal, so it tracks it.
        @test P._SME_MIN_EXACT32 == 3 * P._SME_MR32
    else
        # Geometry stays well formed off the feature so the IR strings still build.
        @test P._SME_L32 == 16
    end
end

@testitem "SME Float32 block sizes obey the same derivation" begin
    using PureBLAS
    const P = PureBLAS
    # The SAME formulas as the Float64 case, with `sizeof(T)` and the register tile substituted —
    # which is the point: one derivation serves both precisions, so neither carries a literal.
    for (m, n, k) in ((2048, 2048, 2048), (512, 512, 512), (100, 37, 53), (4096, 4096, 4096))
        MC, NC, KC = P._sme_blocks(Float32, m, n, k)
        @test 0 < MC <= max(m, P._SME_MR32)
        @test 0 < KC <= k
        # Tile-aligned ONLY when the block is a genuine split; a single block takes the true extent
        # and the kernel predicates its last tile. m=100 and k=53 are the cases that must not round.
        @test MC == m || MC % P._SME_MR32 == 0
        @test KC == k || KC % P._SME_L32 == 0
        @test NC >= n
        @test KC * NC * sizeof(Float32) <= P._SME_PANEL_BUDGET + KC * P._SME_NR32 * sizeof(Float32)
    end
end

@testitem "SME Float32 tile floor admits one whole tile and declines below it" begin
    using PureBLAS
    const P = PureBLAS
    MR = P._SME_MR32
    # ONE whole register tile each way is the admission criterion for a tile-exact shape, measured
    # at k = 10, 64 and 256 (the table on `_sme_tile_ok32`): one tile wins at every depth and
    # nothing below it does. This is where the Float32 floor parts company with the Float64 one,
    # which needs two tiles -- so it is asserted rather than assumed to follow.
    @test P._sme_tile_ok32(MR, MR)
    @test P._sme_tile_ok32(2 * MR, 2 * MR)
    @test !P._sme_tile_ok32(MR - 1, 4096)
    # A RAGGED shape has to clear the higher floor instead, because its predicated edge tile can
    # cost more than the tile earns at small k -- 1.25 and 1.5 tiles measure 0.34x and 0.48x there.
    @test !P._sme_tile_ok32(MR + 8, MR + 8)
    @test !P._sme_tile_ok32(2 * MR + 1, 2 * MR + 1)
    @test P._sme_tile_ok32(MR + 8, P._SME_MIN_EXACT32)
    # THE TWO FLOORS DIVERGE, and the clearest witness is an extent that is tile-exact for Float64
    # and ragged for Float32 -- a 32-bit tile is twice as wide, so half the extents that divide the
    # 64-bit tile do not divide it. At `_SME_MR32 + _SME_MR` the Float64 predicate takes its exact
    # path and the Float32 one falls to its ragged floor and declines.
    @test P._sme_tile_ok(P._SME_MR32 + P._SME_MR, P._SME_MR32 + P._SME_MR)
    @test !P._sme_tile_ok32(P._SME_MR32 + P._SME_MR, P._SME_MR32 + P._SME_MR)
end

@testitem "SME Float32 gemm! matches the oracle on ragged shapes" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F32 || P._SME_ENTRY32[] === C_NULL
        @test_skip "no SME Float32 route on this machine"
    else
        # The reference accumulates in Float64, so this compares against the EXACT product rather
        # than against another Float32 summation order — a kernel that merely reorders the sum
        # would otherwise pass. The tolerance is a Float32 one, scaled by depth.
        MR = P._SME_MR32
        @testset "m=$m n=$n k=$k tA=$tA alpha=$al beta=$be" for (m, n, k) in (
                    (2MR, 2MR, P._SME_L32), (2MR + 1, 2MR + 3, P._SME_L32 + 1),
                    (3MR, 2MR, 10), (2MR, 3MR + 5, 64), (2MR + 7, 2MR + 11, 17),
                ),
                tA in (false, true),
                (al, be) in ((1.0f0, 0.0f0), (1.5f0, 0.5f0), (0.0f0, 1.0f0))
            A = tA ? rand(Float32, k, m) : rand(Float32, m, k)
            B = rand(Float32, k, n)
            C = rand(Float32, m, n)
            got = copy(C)
            P.gemm!(got, A, B; alpha = al, beta = be, transA = tA ? 'T' : 'N', transB = 'N')
            opA = tA ? transpose(Float64.(A)) : Float64.(A)
            want = Float64(al) .* (opA * Float64.(B)) .+ Float64(be) .* Float64.(C)
            den = maximum(abs, want)
            @test maximum(abs.(Float64.(got) .- want)) <= 1.0e-5 * max(den, 1.0)
        end
    end
end

@testitem "SME Float32 eligible calls decline the worker pool" begin
    using PureBLAS
    const P = PureBLAS
    if !P._SME_F32 || P._SME_ENTRY32[] === C_NULL
        @test_skip "no SME Float32 route on this machine"
    else
        # The matrix unit is shared by the cluster, so splitting an SME call across workers queues
        # them behind one unit instead of dividing the work. `_sme_owns` at the threaded entry is
        # the only place that can be decided — a guard inside the chunk body runs after the split.
        MR = P._SME_MR32
        C = zeros(Float32, 4MR, 4MR); A = rand(Float32, 4MR, 64); B = rand(Float32, 64, 4MR)
        @test P._sme_owns(Float32, 4MR, 4MR, 64, false, false, false, false, C, A, B)
        # One whole tile each way is ON the floor, so the route owns it and the pool stays out.
        @test P._sme_owns(Float32, MR, MR, 64, false, false, false, false, C, A, B)
        # Below the floor the route declines and the pool is free to split as usual.
        @test !P._sme_owns(Float32, MR - 1, MR - 1, 64, false, false, false, false, C, A, B)
        # A conjugated operand is not this kernel's shape at either precision.
        @test !P._sme_owns(Float32, 4MR, 4MR, 64, false, false, true, false, C, A, B)
        # THE GUARD REACHES BEYOND gemm, AND THAT IS THE POINT RATHER THAN A SIDE EFFECT. `symm`
        # asks the same predicate before sizing its pool, and its own test already admits Float32,
        # so a Float32 symm whose sub-gemm the route owns declines the split for the same reason:
        # otherwise each worker chunk reaches the route separately and contends for one shared unit.
        Cs = zeros(Float32, 4MR, 4MR); Bs = rand(Float32, 4MR, 4MR)
        @test P._symm_sme_owns(Float32, 4MR, 4MR, 4MR, Cs, Bs)
        @test !P._symm_sme_owns(
            Float32, MR - 1, MR - 1, MR - 1,
            zeros(Float32, MR - 1, MR - 1), rand(Float32, MR - 1, MR - 1)
        )
    end
end

@testitem "SME Float32 results are identical across worker counts" begin
    using PureBLAS
    const P = PureBLAS
    if !P._SME_F32 || P._SME_ENTRY32[] === C_NULL
        @test_skip "no SME Float32 route on this machine"
    else
        # req#11: the result may not depend on how many workers ran it. Adding a route is exactly
        # the change that breaks this, by keying a predicate on a chunk's own extent instead of on
        # the route token — so both a shape the route OWNS and one just under its floor are checked,
        # because the second is the one that actually gets split.
        MR = P._SME_MR32
        using Base.Threads: nthreads
        if nthreads() < 2
            @test_skip "needs >= 2 julia threads to split anything"
        else
            for (m, n, k) in ((4MR, 4MR, 64), (2MR - 1, 4MR, 64))
                A = rand(Float32, m, k); B = rand(Float32, k, n)
                P.set_num_threads(1)
                base = zeros(Float32, m, n)
                P.gemm!(base, A, B)
                for nt in 2:min(4, nthreads())
                    P.set_num_threads(nt)
                    got = zeros(Float32, m, n)
                    P.gemm!(got, A, B)
                    @test got == base
                end
            end
            P.set_num_threads(1)
        end
    end
end

@testitem "SME one-pass syrk and syr2k match the reference, allocate nothing, ignore the worker count" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_SYRK_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        rk!(C, A, B, two, u, t, al, be) = two ?
            P.syr2k!(C, A, B; uplo = u, trans = t, alpha = al, beta = be) :
            P.syrk!(C, A; uplo = u, trans = t, alpha = al, beta = be)
        alloc(f, a...) = (f(a...); @allocated f(a...))
        # n on and off the tile, at the floor of one register tile and below it; k below one depth
        # block, ragged, and deep.
        @testset "two=$two n=$n k=$k $u$t alpha=$al beta=$be" for two in (false, true),
                n in (9, 16, 17, 32, 50, 97, 128, 200, 257), k in (1, 7, 33, 300), u in ('U', 'L'),
                t in ('N', 'T'), (al, be) in ((1.0, 0.0), (-1.0, 1.0), (0.5, 0.3))
            A = t == 'N' ? randn(n, k) : randn(k, n); B = randn(size(A)...); C0 = randn(n, n)
            G = t == 'N' ? (two ? A * B' + B * A' : A * A') : (two ? A' * B + B' * A : A' * A)
            pick = u == 'U' ? triu : tril
            rest = u == 'U' ? (X -> tril(X, -1)) : (X -> triu(X, 1))
            c0 = P._SME_CALLS[]
            C = copy(C0); rk!(C, A, B, two, u, t, al, be)
            P._sme_syrk_owns(Float64, n, C, A, two ? B : A) && @test P._SME_CALLS[] > c0
            @test pick(C) ≈ pick(al * G + be * C0) rtol = 1.0e-12
            @test rest(C) == rest(C0)                      # the other triangle is not written
            # C inside a parent whose leading dimension is not a whole number of vectors.
            if k == 7
                W0 = randn(n + 3, n + 2); W = copy(W0); V = view(W, 2:(n + 1), 2:(n + 1))
                rk!(V, A, B, two, u, t, al, be)
                @test pick(V) ≈ pick(al * G + be * W0[2:(n + 1), 2:(n + 1)]) rtol = 1.0e-12
                @test rest(V) == rest(W0[2:(n + 1), 2:(n + 1)]) && W[1, :] == W0[1, :] &&
                    W[end, :] == W0[end, :] && W[:, 1] == W0[:, 1] && W[:, end] == W0[:, end]
            end
            if k == 33 && n in (97, 200)
                @test alloc(rk!, C, A, B, two, u, t, al, be) == 0
                bits = map((1, Threads.nthreads())) do nt
                    P.set_num_threads(nt); C1 = copy(C0); rk!(C1, A, B, two, u, t, al, be)
                    copy(reinterpret(UInt64, C1))
                end
                P.set_num_threads(1)
                @test bits[1] == bits[2]
            end
        end
    end
end

@testitem "SME symmetric expansion mirrors one triangle and symm reaches it" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_SYRK_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        @testset "n=$n up=$up" for n in (1, 7, 8, 9, 16, 31, 50, 64, 100), up in (true, false)
            A = randn(n, n); A[1, 1] = -0.0
            # The triangle that is not stored holds NaN.
            for j in 1:n, i in 1:n
                (up ? i > j : i < j) && (A[i, j] = NaN)
            end
            np = cld(n, P._SME_L) * P._SME_L
            D = fill(7.0, np + 3, n + 1)
            P._sme_symexp!(view(D, 1:n, 1:n), up, A, n)
            want = up ? Matrix(Symmetric(A, :U)) : Matrix(Symmetric(A, :L))
            @test reinterpret(UInt64, D[1:n, 1:n]) == reinterpret(UInt64, want)
            @test all(==(7.0), D[(np + 1):end, :]) && all(==(7.0), D[:, n + 1])
        end
        alloc(f, a...) = (f(a...); @allocated f(a...))
        sm!(C, A, B, s, u) = P.symm!(C, A, B; side = s, uplo = u, alpha = 0.7, beta = 0.3)
        @testset "symm n=$n $s$u" for n in (32, 50, 100, 129), s in ('L', 'R'), u in ('U', 'L')
            A = randn(n, n); S = Matrix(Symmetric(A, Symbol(u)))
            for j in 1:n, i in 1:n
                (u == 'U' ? i > j : i < j) && (A[i, j] = NaN)
            end
            B = s == 'L' ? randn(n, 40) : randn(40, n); C0 = randn(size(B)...); C = copy(C0)
            sm!(C, A, B, s, u)
            @test C ≈ 0.7 * (s == 'L' ? S * B : B * S) + 0.3 * C0 rtol = 1.0e-12
            @test alloc(sm!, C, A, B, s, u) == 0
            # Float32 takes the expansion of the core.
            A4 = Float32.(S); B4 = Float32.(B); C4 = zeros(Float32, size(B)...)
            P.symm!(C4, A4, B4; side = s, uplo = u)
            @test C4 ≈ (s == 'L' ? A4 * B4 : B4 * A4) rtol = 1.0f-4
        end
    end
end

@testitem "SME one-pass trmm matches the reference, allocates nothing, ignores the worker count" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_TRMM_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        tm!(B, A, s, u, t, d, al) = P.trmm!(B, A; side = s, uplo = u, transA = t, diag = d, alpha = al)
        alloc(f, a...) = (f(a...); @allocated f(a...))
        # k on and off the tile, one group and several; `o` is B's extent across the triangle.
        @testset "k=$k o=$o $s$u$t$d alpha=$al" for k in (12, 16, 21, 32, 33, 48, 65, 100, 128, 257), o in (8, 13, 40, 100),
                s in ('L', 'R'), u in ('U', 'L'), t in ('N', 'T'), d in ('N', 'U'), al in (1.0, 0.7)
            A = randn(k, k)
            M = u == 'U' ? triu(A) : tril(A)
            d == 'U' && (M[diagind(M)] .= 1)
            # The triangle trmm must not reference holds NaN.
            for j in 1:k, i in 1:k
                ((u == 'U' && i > j) || (u == 'L' && i < j)) && (A[i, j] = NaN)
            end
            Mo = t == 'N' ? M : Matrix(M')
            B0 = s == 'L' ? randn(k, o) : randn(o, k)
            want = s == 'L' ? al * (Mo * B0) : al * (B0 * Mo)
            c0 = P._SME_CALLS[]
            B = copy(B0); tm!(B, A, s, u, t, d, al)
            P._sme_trmm_owns(k, o, A, B) && @test P._SME_CALLS[] > c0
            @test B ≈ want rtol = 1.0e-12
            if o == 100 && k in (48, 100)
                @test alloc(tm!, B, A, s, u, t, d, al) == 0
                bits = map((1, Threads.nthreads())) do nt
                    P.set_num_threads(nt); B1 = copy(B0); tm!(B1, A, s, u, t, d, al)
                    copy(reinterpret(UInt64, B1))
                end
                P.set_num_threads(1)
                @test bits[1] == bits[2]
            end
        end
    end
end

@testitem "SME trmv kernel matches the reference, allocates nothing, ignores the worker count" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_GEMV_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        tv!(A, x, d) = P.trmv!(A, x; uplo = 'U', trans = 'N', diag = d)
        alloc(f, a...) = (f(a...); @allocated f(a...))
        lo = P._SME_TRMV_MIN; hi = P._SME_TRMV_MAX
        # Both bounds, every block width, orders on and off a whole block; `pad` rows below the
        # triangle make the column stride differ from the order.
        @testset "n=$n diag=$d pad=$pad" for n in (lo - 1, lo, 100, 127, 128, 129, 200, 255, 256, 300, 511, 512, 700, 1023, 1030, hi, hi + 1),
                d in ('N', 'U'), pad in (0, 3)
            (n > 1030 && (d == 'U' || pad != 0)) && continue
            B = fill(NaN, n + pad, n); A = view(B, 1:n, :)
            for j in 1:n, i in 1:j
                A[i, j] = randn()
            end
            M = triu(A[1:n, 1:n]); d == 'U' && (M[diagind(M)] .= 1)
            xx = randn(n + 16); x = view(xx, 9:(n + 8)); x0 = copy(x); guard = copy(xx)
            c0 = P._SME_GEMV_CALLS[]
            tv!(A, x, d)
            # Past `hi` the two-sweep path runs its cover on the unit as well.
            n <= hi && @test (P._SME_GEMV_CALLS[] > c0) == (n >= lo)
            @test x ≈ M * x0 rtol = 1.0e-12
            @test xx[1:8] == guard[1:8] && xx[(n + 9):end] == guard[(n + 9):end]
            if pad == 0 && n in (lo, 129, 512)
                @test alloc(tv!, A, x, d) == 0
                bits = map((1, Threads.nthreads())) do nt
                    P.set_num_threads(nt); x1 = copy(x0); tv!(A, x1, d)
                    copy(reinterpret(UInt64, x1))
                end
                P.set_num_threads(1)
                @test bits[1] == bits[2]
                # Float32 never reaches the Float64 kernel.
                A4 = Float32.(M); x4 = Float32.(x0); c1 = P._SME_GEMV_CALLS[]
                P.trmv!(A4, x4; uplo = 'U', trans = 'N', diag = d)
                @test P._SME_GEMV_CALLS[] == c1
                @test x4 ≈ Float32.(M * x0) rtol = 1.0f-3
            end
        end
    end
end

@testitem "SME one-pass trsm matches the reference, allocates nothing, ignores the worker count" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    if !P._SME_F64 || P._SME_TRMM_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        ts!(B, A, s, u, t, d, al) = P.trsm!(B, A; side = s, uplo = u, transA = t, diag = d, alpha = al)
        alloc(f, a...) = (f(a...); @allocated f(a...))
        # k on and off the tile, one block and several, above the ceiling; `o` is B's extent across
        # the triangle; `pad` rows of padding make the leading dimensions differ from the extents.
        @testset "k=$k o=$o $s$u$t$d alpha=$al pad=$pad" for k in (31, 32, 33, 48, 65, 100, 128, 257, 530), o in (8, 32, 45, 100),
                s in ('L', 'R'), u in ('U', 'L'), t in ('N', 'T'), d in ('N', 'U'), (al, pad) in ((1.0, 0), (0.7, 3))
            (k > 257 && (o != 45 || d == 'U')) && continue
            Af = randn(k + pad, k) ./ 2k
            A = view(Af, 1:k, :)
            for i in 1:k
                A[i, i] = 1 + abs(A[i, i])
            end
            M = u == 'U' ? triu(A) : tril(A)
            d == 'U' && (M[diagind(M)] .= 1)
            # The triangle trsm must not reference holds NaN.
            for j in 1:k, i in 1:k
                ((u == 'U' && i > j) || (u == 'L' && i < j)) && (A[i, j] = NaN)
            end
            Mo = t == 'N' ? M : Matrix(M')
            B0 = s == 'L' ? randn(k + pad, o) : randn(o + pad, k)
            rows = 1:(s == 'L' ? k : o)
            want = s == 'L' ? al * (Mo \ B0[rows, :]) : al * (B0[rows, :] / Mo)
            c0 = P._SME_CALLS[]
            Bf = copy(B0); B = view(Bf, rows, :); ts!(B, A, s, u, t, d, al)
            P._sme_trsm_owns(s == 'L', k, o, A, B) && @test P._SME_CALLS[] > c0
            @test B ≈ want rtol = 1.0e-11
            @test Bf[(last(rows) + 1):end, :] == B0[(last(rows) + 1):end, :]
            if al == 1.0 && P._sme_trsm_owns(s == 'L', k, o, A, B)
                # Inverses from the core at an order that inverts in streaming mode by default.
                B2 = copy(B0); P._sme_trsm!(s == 'L', u == 'U', t == 'T', d == 'U', A, view(B2, rows, :), true)
                @test view(B2, rows, :) ≈ want rtol = 1.0e-11
            end
            if o == 100 && k in (48, 100) || k == 530
                @test alloc(ts!, B, A, s, u, t, d, al) == 0
                bits = map((1, Threads.nthreads())) do nt
                    P.set_num_threads(nt); B1 = copy(B0); ts!(view(B1, rows, :), A, s, u, t, d, al)
                    copy(reinterpret(UInt64, B1))
                end
                P.set_num_threads(1)
                @test bits[1] == bits[2]
            end
        end
        # getri solves with a triangle it has just written (inverses from the core).
        for n in (32, 40, 64)
            G = randn(n, n) + n * I; F = copy(G); ip = zeros(Int, n)
            P.getrf!(F, ip); P.getri!(F, ip)
            @test F * G ≈ I rtol = 1.0e-10
            @test alloc(P.getri!, F, ip) == 0
        end
        # The solve for a triangle the core has just written: the one-pass route where it owns
        # the shape, the public routine elsewhere, the same solution either way.
        fr!(B, A, s, u, t) = P._trsm_fresh!(B, A; side = s, uplo = u, transA = t, diag = 'N')
        for k in (16, 32, 48, 100), s in ('L', 'R'), u in ('U', 'L'), t in ('N', 'T')
            A = (u == 'U' ? triu(randn(k, k)) : tril(randn(k, k))) + 8I
            B0 = s == 'L' ? randn(k, 40) : randn(40, k); B = copy(B0); c0 = P._SME_CALLS[]
            fr!(B, A, s, u, t)
            @test (P._SME_CALLS[] > c0) == P._sme_trsm_owns(s == 'L', k, 40, A, B)
            Ao = t == 'N' ? A : Matrix(A')
            @test (s == 'L' ? Ao * B : B * Ao) ≈ B0 rtol = 1.0e-11
            @test alloc(fr!, B, A, s, u, t) == 0
        end
        # Float32 keeps the routes of the core.
        A4 = Float32.(triu(randn(64, 64)) + 8I); B4 = randn(Float32, 64, 64); X4 = copy(B4)
        P.trsm!(X4, A4; side = 'L', uplo = 'U')
        @test A4 * X4 ≈ B4 rtol = 1.0f-3
        # The inverses of the diagonal blocks in both layouts; the other triangle holds NaN.
        for k in (1, 7, 16, 39), up in (true, false), unit in (true, false), trn in (false, true)
            T = up ? triu(randn(k, k)) + 4I : tril(randn(k, k)) + 4I
            Tn = copy(T)
            for j in 1:k, i in 1:k
                (up ? i > j : i < j) && (Tn[i, j] = NaN)
            end
            unit && (T[diagind(T)] .= 1; Tn[diagind(Tn)] .= NaN)
            nblk = cld(k, 16); D = fill(NaN, 16, 16 * nblk)
            GC.@preserve Tn D P._sme_trsm_inv!(pointer(D), pointer(Tn), k, k, up, unit, trn)
            for g in 0:(nblk - 1)
                r = (16g + 1):min(k, 16g + 16); nb = length(r); S = D[:, (16g + 1):(16g + 16)]
                @test (trn ? S[1:nb, 1:nb]' : S[1:nb, 1:nb]) ≈ inv(T[r, r]) rtol = 1.0e-12
                @test all(iszero, S[(nb + 1):end, 1:nb])
            end
        end
    end
end

@testitem "SME streaming packs equal the generic pack and keep one triangle" begin
    using PureBLAS
    const P = PureBLAS
    if !P._SME_F64 || P._SME_TRMM_ENTRY[] === C_NULL
        @test_skip "no SME on this machine"
    else
        MR = P._SME_MR; L = P._SME_L
        generic!(Ap, A, lda, ic, pc, mce, kce, kpad, al) = invoke(
            P._sme_pack_A!, Tuple{Ptr{T}, Ptr{T}, Int, Int, Int, Int, Int, Int, T} where {T},
            Ap, A, lda, ic, pc, mce, kce, kpad, al
        )
        A = randn(70, 60); lda = 70
        p1 = fill(NaN, 8192); p2 = fill(NaN, 8192)
        same(len) = all(i -> isequal(p1[i], p2[i]) || p1[i] == p2[i], 1:len) && all(isnan, view(p2, (len + 1):(len + 64)))
        @testset "plain and scaled, mce=$mce kce=$kce alpha=$al" for mce in (0, 1, 8, 15, 16, 17, 33, 50),
                kce in (0, 1, 8, 9, 33), al in (1.0, -0.3), (ic, pc) in ((0, 0), (3, 5))
            kpad = cld(kce, L) * L; len = cld(mce, MR) * MR * kpad
            fill!(p1, NaN); fill!(p2, NaN)
            GC.@preserve A p1 p2 begin
                generic!(pointer(p1), pointer(A), lda, ic, pc, mce, kce, kpad, al)
                P._sme_pack_A!(pointer(p2), pointer(A), lda, ic, pc, mce, kce, kpad, al)
            end
            @test same(len)
        end
        # A block of a triangular matrix: rows `ic ..`, columns `pc ..`, against the plain pack of
        # a copy that holds zero outside the triangle. The source holds NaN there.
        @testset "triangle, upper=$up strict=$st mce=$mce kce=$kce at ($ic, $pc)" for up in (true, false),
                st in (true, false), mce in (1, 9, 16, 21, 40), kce in (1, 8, 19, 40),
                (ic, pc) in ((0, 0), (16, 16), (16, 0), (0, 16), (5, 11), (19, 3))
            keep(i, j) = up ? (i < j || (i == j && !st)) : (i > j || (i == j && !st))
            M = [keep(i, j) ? A[i, j] : 0.0 for i in 1:70, j in 1:60]
            N = [keep(i, j) ? A[i, j] : NaN for i in 1:70, j in 1:60]
            kpad = cld(kce, L) * L; len = cld(mce, MR) * MR * kpad
            fill!(p1, NaN); fill!(p2, NaN)
            GC.@preserve M N p1 p2 begin
                P._sme_pack_A!(pointer(p1), pointer(M), lda, ic, pc, mce, kce, kpad, 1.0)
                P._sme_pack_A_tri!(pointer(p2), pointer(N), lda, ic, pc, mce, kce, kpad, up, st)
            end
            @test same(len)
            # The B layout: depth along the rows `ic ..`, `kce` of them, over `mce` columns `pc ..`.
            dpad = cld(mce, L) * L; ncb = cld(kce, MR) * MR ÷ L; blen = ncb * L * dpad
            fill!(p1, NaN); fill!(p2, NaN)
            GC.@preserve M N p1 p2 begin
                P._sme_packb!(pointer(p1), pointer(M) + (ic + pc * lda) * 8, lda, dpad, mce, kce, ncb)
                P._sme_packb_tri!(pointer(p2), pointer(N) + (ic + pc * lda) * 8, lda, dpad, mce, kce, ncb, pc - ic, up, st)
            end
            @test same(blen)
        end
    end
end

@testitem "dsymm through the C entry at the orders of the matrix unit" begin
    using LinearAlgebra
    for (m, n) in ((32, 32), (33, 40), (64, 48), (100, 64), (16, 100)), side in ('L', 'R'), uplo in ('U', 'L')
        ka = side == 'L' ? m : n
        S = [sin(i * j + 0.3 * (i + j)) for i in 1:ka, j in 1:ka]
        A = [(uplo == 'U' ? i <= j : i >= j) ? S[i, j] : NaN for i in 1:ka, j in 1:ka]
        B = [cos(i + 2j) for i in 1:m, j in 1:n]; C0 = [sin(3i - j) for i in 1:m, j in 1:n]; C = copy(C0)
        ch = UInt8[side, uplo]; dims = Int64[m, n, ka]; sc = [0.75, -0.5]
        GC.@preserve A B C ch dims sc PureBLAS.dsymm_64_(
            pointer(ch, 1), pointer(ch, 2), pointer(dims, 1), pointer(dims, 2), pointer(sc, 1), pointer(A), pointer(dims, 3),
            pointer(B), pointer(dims, 1), pointer(sc, 2), pointer(C), pointer(dims, 1), Clong(1), Clong(1)
        )
        @test C ≈ (side == 'L' ? 0.75 * S * B : 0.75 * B * S) - 0.5 * C0
    end
end

@testitem "getrf and getri: same bits at one thread and at all threads, orders 64 to 768" begin
    using Random
    P = PureBLAS
    bits(A) = collect(reinterpret(UInt64, vec(A)))
    nt0 = P.get_num_threads()
    try
        for n in (64, 128, 192, 256, 384, 448, 512, 640, 768), m in (n, n + 40)
            G = randn(Xoshiro(n + m), m, n)
            lu(nt) = (P.set_num_threads(nt); X = copy(G); ip = zeros(Int, n); P.getrf!(X, ip); (bits(X), ip))
            @test lu(1) == lu(Threads.nthreads())
            m == n || continue
            inv(nt) = (P.set_num_threads(nt); X = copy(G); ip = zeros(Int, n); P.getrf!(X, ip); P.getri!(X, ip); bits(X))
            @test inv(1) == inv(Threads.nthreads())
        end
    finally
        P.set_num_threads(nt0)
    end
end
