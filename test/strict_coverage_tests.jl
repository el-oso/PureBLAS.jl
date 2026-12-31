# StrictMode checks over the argument types the native API admits and src/verify.jl does not list:
# Float32 and ComplexF32, operands of two element types, `PtrVector`/`PtrMatrix`, and row-stepped views.
# They run here, in the test tier, so a user's build of PureBLAS pays nothing for them.
#
# Every item starts with a control: a toy that breaks the property, which the check must flag. An
# accepted finding is a line in test/strict_coverage_baseline.txt; an item fails on a finding that is not
# listed, and on a listed one that no longer occurs.

@testmodule StrictCov begin
    using StrictMode, StrictModeTest, Test
    import PureBLAS as P

    # The violation text when `f` raises a `StrictViolation`, `nothing` when it returns. Any other
    # exception is a defect of the test and propagates.
    function violation(f)
        try
            f()
            return nothing
        catch e
            e isa StrictMode.StrictViolation || rethrow()
            return sprint(showerror, e)
        end
    end

    const ELTYPES = (Float32, Float64, ComplexF32, ComplexF64)

    # The three carriers of a vector or a matrix: `Array`, the pointer wrapper the C entries pass, and a
    # view whose first index is a step range (non-unit row stride).
    vec_carriers(::Type{T}) where {T} = (Vector{T}, P.PtrVector{T}, typeof(view(zeros(T, 4), 1:2:3)))
    mat_carriers(::Type{T}) where {T} = (Matrix{T}, P.PtrMatrix{T}, typeof(view(zeros(T, 4, 4), 1:2:3, :)))

    # One entry is a function and the shape of its positional call: :V a vector, :M a matrix, :S a
    # scalar, all of the element type; :R a vector of its real type; :I a pivot vector.
    const LEVEL1 = (
        (P.axpy!, (:V, :S, :V)), (P.scal!, (:S, :V)), (P.blascopy!, (:V, :V)), (P.swap!, (:V, :V)),
        (P.dot, (:V, :V)), (P.dotu, (:V, :V)), (P.nrm2, (:V,)), (P.asum, (:V,)), (P.iamax, (:V,)),
    )
    const LEVEL23 = (
        (P.gemv!, (:V, :M, :V)), (P.ger!, (:S, :V, :V, :M)), (P.trmv!, (:M, :V)), (P.trsv!, (:M, :V)),
        (P.symv!, (:V, :M, :V)),
        (P.gemm!, (:M, :M, :M)), (P.trsm!, (:M, :M)), (P.trmm!, (:M, :M)), (P.syrk!, (:M, :M)),
        (P.symm!, (:M, :M, :M)),
    )
    const FACTOR = (
        (P.potrf!, (:M,)), (P.getrf!, (:M, :I)), (P.geqrf!, (:M, :V)), (P.getrs!, (:M, :I, :M)),
        (P.potrs!, (:M, :M)), (P.gesvd_vals!, (:M, :R)),
    )

    slot(s::Symbol, ::Type{T}, c::Int) where {T} =
        s === :V ? vec_carriers(T)[c] : s === :M ? mat_carriers(T)[c] : s === :S ? T :
        s === :R ? Vector{real(T)} : Vector{Int}

    # Every element type on every carrier, the same carrier for each array operand.
    uniform(shape) = [Tuple(slot(s, T, c) for s in shape) for T in ELTYPES for c in 1:3]
    # Two element types in one call: the first array operand (the output, where there is one) and the
    # scalar are complex, every other array operand is real.
    function mixed(shape)
        count(in((:V, :M)), shape) >= 2 || return Tuple[]
        out = Tuple[]
        for R in (Float32, Float64)
            first_array = findfirst(in((:V, :M)), shape)
            push!(out, Tuple(slot(s, (i == first_array || s === :S) ? Complex{R} : R, 1) for (i, s) in enumerate(shape)))
        end
        return out
    end
    signatures(shape) = vcat(uniform(shape), mixed(shape))

    label(f, types) = string(nameof(f), "(", join(types, ", "), ")")

    # Prove `guarantees` for each signature of each entry on its own, so one failure does not hide the
    # next. Returns the number proven and the failures as `label => violation text`.
    function sweep(entries; guarantees)
        n = 0
        fails = Pair{String, String}[]
        for (f, shape) in entries, types in signatures(shape)
            hasmethod(f, types) || continue
            n += 1
            v = violation(() -> test_signatures([(f, types)]; guarantees))
            isnothing(v) || push!(fails, label(f, types) => v)
        end
        return n, fails
    end

    # The accepted findings of one section of test/strict_coverage_baseline.txt (`<section><TAB><key>`).
    function baseline(section::AbstractString)
        file = joinpath(pkgdir(P), "test", "strict_coverage_baseline.txt")
        keys = String[]
        for l in eachline(file)
            (isempty(strip(l)) || startswith(l, '#')) && continue
            s, k = split(l, '\t'; limit = 2)
            s == section && push!(keys, k)
        end
        return keys
    end

    # Compare findings with the accepted ones: a new one fails, and so does an accepted one that is gone.
    function judge(section::AbstractString, fails)
        known = baseline(section)
        found = first.(fails)
        for (k, v) in fails
            k in known || println("NEW\t", section, '\t', k, isempty(v) ? "" : "\n" * v)
        end
        gone = setdiff(known, found)
        isempty(gone) || println("no longer found, remove from the baseline:\n  ", join(gone, "\n  "))
        @test isempty(setdiff(found, known))
        @test isempty(gone)
        return nothing
    end

    # ── controls ─────────────────────────────────────────────────────────────────────────────────
    # A workspace of one fixed element type behind a method that takes any: stable at Float64, a union
    # at every other element type.
    const CTL_POOL = Ref(Float64[])
    function ctl_pool(x::AbstractVector{T}) where {T}
        w = length(CTL_POOL[]) >= length(x) ? CTL_POOL[] : Vector{T}(undef, length(x))
        copyto!(w, 1, x, 1, length(x))
        return w
    end
    # A captured variable that is assigned inside the closure is boxed.
    function ctl_box(x::AbstractVector{T}) where {T}
        s = zero(T)
        foreach(v -> (s += v), x)
        return s
    end
    # A threaded helper with no method for the pointer wrapper, behind a branch on the worker count.
    ctl_helper(x::DenseArray) = length(x)
    ctl_kernel(x::AbstractVector, nw::Int) = nw > 1 ? ctl_helper(x) : 0
    ctl_entry(p::Ptr{Float64}, n::Int, nw::Int) = ctl_kernel(P.PtrVector{Float64}(p, n), nw)
    ctl_fine(x::Float64) = x + 1.0
    # A result that depends on what ran before: the pool keeps its first element type, and a later
    # call of another element type reads converted values back.
    const CTL_HIST = Ref{Vector{Float64}}(Float64[])
    function ctl_history(x::Vector{T}) where {T}
        length(CTL_HIST[]) == length(x) || (CTL_HIST[] = zeros(length(x)))
        w = CTL_HIST[]
        s = zero(T)
        for i in eachindex(x)
            s += x[i] + T(w[i])
            w[i] = real(x[i])
        end
        return s
    end
    # Per-thread state indexed by `threadid()` and still in use after a point where the task can move.
    const CTL_BUFS = [zeros(4) for _ in 1:Threads.maxthreadid()]
    function ctl_threadid(v::Float64)
        b = CTL_BUFS[Threads.threadid()]
        yield()
        b[1] = v
        return nothing
    end
    ctl_local(v::Float64) = (b = zeros(4); b[1] = v; nothing)
end

# Positive controls for the signature sweeps below, then the BLAS-1 sweep. Expected time: see
# the per-item figures in the header of test/strict_coverage_baseline.txt.
@testitem "strict coverage: BLAS-1 signatures over element types and carriers" tags = [:checks] setup = [StrictCov] begin
    using StrictMode, StrictModeTest
    using .StrictCov: violation, sweep, judge, LEVEL1, ctl_pool, ctl_box
    @test StrictMode.checks_enabled()
    # Controls: the fixed-type pool passes at Float64 and is flagged at Float32, the element type
    # src/verify.jl does not list; the boxed capture is flagged.
    @test isnothing(violation(() -> test_signatures([(ctl_pool, (Vector{Float64},))]; guarantees = (:typestable,))))
    @test !isnothing(violation(() -> test_signatures([(ctl_pool, (Vector{Float32},))]; guarantees = (:typestable,))))
    @test !isnothing(violation(() -> test_signatures([(ctl_box, (Vector{Float32},))]; guarantees = (:noboxing,))))

    n, fails = sweep(LEVEL1; guarantees = (:typestable, :noboxing))
    @test n >= 100          # 9 entries on 4 element types and 3 carriers, plus the mixed pairs
    judge("signatures", fails)
end

@testitem "strict coverage: BLAS-2/3 signatures over element types and carriers" tags = [:checks] setup = [StrictCov] begin
    using StrictMode, StrictModeTest
    using .StrictCov: sweep, judge, LEVEL23
    @test StrictMode.checks_enabled()
    n, fails = sweep(LEVEL23; guarantees = (:typestable, :noboxing))
    @test n >= 120
    judge("signatures", fails)
end

@testitem "strict coverage: factorization signatures over element types and carriers" tags = [:checks] setup = [StrictCov] begin
    using StrictMode, StrictModeTest
    using .StrictCov: sweep, judge, FACTOR
    @test StrictMode.checks_enabled()
    n, fails = sweep(FACTOR; guarantees = (:typestable, :noboxing))
    @test n >= 72
    judge("signatures", fails)
end

# Every call in a compiled signature must resolve to a method. A call that cannot is a `MethodError`
# on a branch no test may take: a threaded helper with no method for `PtrVector` is this shape.
# Scope: the C entry points and the BLAS-1 kernels and chunk bodies under them. The whole package has
# about 20,000 compiled signatures, too many for one item.
@testitem "strict coverage: every call in a compiled signature resolves" tags = [:checks] setup = [StrictCov] begin
    using StrictMode, StrictModeTest
    import PureBLAS as P
    using .StrictCov: violation, judge
    # Control: the helper has no method for the pointer wrapper; the clean function passes.
    x = zeros(8)
    GC.@preserve x StrictCov.ctl_entry(pointer(x), 8, 1)
    StrictCov.ctl_fine(1.0)
    v = violation(() -> test_calls(StrictCov; only = [:ctl_entry, :ctl_kernel]))
    @test !isnothing(v) && occursin("ctl_helper", v)
    @test isnothing(violation(() -> test_calls(StrictCov; only = [:ctl_fine])))

    # Warm the BLAS-1 kernels with pointer operands, as the C entries call them.
    for T in (Float32, Float64)
        a = randn(T, 64); b = randn(T, 64)
        GC.@preserve a b begin
            pa = P.PtrVector{T}(pointer(a), 64); pb = P.PtrVector{T}(pointer(b), 64)
            P._axpy!(64, T(2), pa, 1, pb, 1); P._scal!(64, T(2), pa, 1); P._copy!(64, pa, 1, pb, 1)
            P._swap!(64, pa, 1, pb, 1); P._dotu(64, pa, 1, pb, 1); P._nrm2(64, pa, 1); P._asum(64, pa, 1)
            P._iamax(64, pa, 1)
        end
    end
    # `test_calls` raises on the first sweep with any report and exempts by function name only, so the
    # reports are read as data (`_call_findings`, the function `test_calls` wraps) and compared one by
    # one. Key: `<report kind><TAB><function and signature><TAB><the call or name it reports>`.
    only = r"_64_$|^_(scal|copy|axpy|swap|dot|nrm2|asum|sumsq|iamax)"
    fs = filter(f -> f.status === :fail, StrictModeTest._call_findings(P; only))
    function key(f)
        kind = something(match(r"^\w+", f.reason), (; match = "report")).match
        detail = match(r"`([^`]*)`", f.reason)
        return string(kind, '\t', f.func, ' ', f.signature, '\t', isnothing(detail) ? first(f.reason, 80) : detail[1])
    end
    judge("calls", unique(key.(fs)) .=> "")
end

# The result of a routine with an owned workspace must not depend on what ran before it in the process:
# not on an earlier call of another element type, and not on an earlier, larger call.
@testitem "strict coverage: pooled routines give the same bits whatever ran before" tags = [:checks] setup = [StrictCov] begin
    using StrictMode, StrictModeTest, LinearAlgebra, Random
    import PureBLAS as P
    using .StrictCov: violation, ELTYPES, ctl_history
    Random.seed!(2612)
    # Control: a pool that keeps values of the previous call.
    @test !isnothing(violation(() -> test_history_invariant(ctl_history, randn(Float32, 8); movers = (() -> ctl_history(randn(8)),))))

    spd(T, n) = (M = randn(T, n, n); M' * M + n * I)
    upper(T, n) = triu!(randn(T, n, n)) + n * I
    # Each routine as `(name, n -> arguments, call)`; the call mutates its arguments and its return
    # value is compared too.
    routines(T) = (
        ("geqrf!", n -> (randn(T, n, n), zeros(T, n)), (A, tau) -> (P.geqrf!(A, tau); nothing)),
        ("getrf!", n -> (randn(T, n, n), zeros(Int, n)), (A, ip) -> (P.getrf!(A, ip); nothing)),
        ("potrf!", n -> (spd(T, n),), A -> (P.potrf!(A); nothing)),
        ("gesvd_vals!", n -> (randn(T, n, n), zeros(real(T), n)), (A, S) -> (P.gesvd_vals!(A, S); nothing)),
        ("syev/heev", n -> (Matrix(Hermitian(randn(T, n, n))),), A -> (T <: Complex ? P._heev!('V', 'L', A) : P._syev!('V', 'L', A))),
        ("gemm!", n -> (zeros(T, n, n), randn(T, n, n), randn(T, n, n)), (C, A, B) -> (P.gemm!(C, A, B); nothing)),
        ("symm!", n -> (zeros(T, n, n), Matrix(Symmetric(randn(T, n, n))), randn(T, n, n)), (C, A, B) -> (P.symm!(C, A, B); nothing)),
        ("syrk!", n -> (zeros(T, n, n), randn(T, n, n)), (C, A) -> (P.syrk!(C, A); nothing)),
        ("trsm!", n -> (randn(T, n, n), upper(T, n)), (B, A) -> (P.trsm!(B, A); nothing)),
        ("trmm!", n -> (randn(T, n, n), upper(T, n)), (B, A) -> (P.trmm!(B, A); nothing)),
        ("trmv!", n -> (upper(T, n), randn(T, n)), (A, x) -> (P.trmv!(A, x); nothing)),
        ("trsv!", n -> (upper(T, n), randn(T, n)), (A, x) -> (P.trsv!(A, x); nothing)),
        ("gemv!", n -> (zeros(T, n), randn(T, n, n), randn(T, n)), (y, A, x) -> (P.gemv!(y, A, x); nothing)),
    )
    # The large size: past the cache-resident route of the complex QR, the largest such threshold among
    # these routines that is derived from the cache sizes. 384 is the floor.
    nbig = max(384, isqrt(P._zqr_unblk_max(ComplexF32) ÷ sizeof(ComplexF32)) + 9)
    failures = String[]
    for (ti, T) in enumerate(ELTYPES), (ri, (name, mk, call)) in enumerate(routines(T)), n in (40, nbig)
        # Movers: the same routine at each other element type, one size up, so it grows every pool the
        # call under test will read.
        movers = Tuple(
            let (_, mk2, call2) = routines(T2)[ri], m = n + 24
                () -> call2(mk2(m)...)
            end for T2 in ELTYPES if T2 !== T
        )
        v = violation(() -> test_history_invariant(call, mk(n)...; movers))
        isnothing(v) || push!(failures, "$name $T n=$n: $v")
    end
    # The ComplexF64 QR pool was grown by the large call, so the blocked route ran.
    @test size(P._opt(P._QR_WS_C)[][1], 1) >= nbig
    isempty(failures) || println(join(failures, "\n"))
    @test isempty(failures)
end

# No registered signature may keep state indexed by `threadid()` in use across a point where the task
# can move to another thread.
@testitem "strict coverage: no threadid-indexed state across a task switch" tags = [:checks] setup = [StrictCov] begin
    using StrictMode, StrictModeTest
    import PureBLAS as P
    using .StrictCov: judge, ctl_threadid, ctl_local
    failed(fs) = filter(f -> f.status === :fail, fs)
    # Controls: the slot chosen by `threadid()` and written after a yield is flagged; a local is not.
    @test !isempty(failed(findings(ctl_threadid, (Float64,); guarantees = (:no_threadid_state,))))
    @test isempty(failed(findings(ctl_local, (Float64,); guarantees = (:no_threadid_state,))))

    fs = audit(P; guarantees = (:no_threadid_state,))
    @test length(fs) >= 190       # the signatures src/verify.jl registers were all scanned
    judge("threadid", [string(f.func, " ", f.signature) => f.reason for f in failed(fs)])
end
