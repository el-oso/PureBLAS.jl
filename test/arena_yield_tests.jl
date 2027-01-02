# A routine keeps its arena borrows across a task switch. The element type here yields inside its
# arithmetic, so many tasks are suspended in the middle of a routine at once, and every result must
# still have the bits of the same call made alone.
@testmodule YieldType begin
    # Float64 arithmetic; every fifth `+ - * /` yields to the scheduler while `EVERY[] > 0`.
    struct YF <: Real
        x::Float64
    end
    const COUNT = Threads.Atomic{Int}(0)
    const EVERY = Ref(0)
    @inline function maybe_yield()
        k = EVERY[]
        k > 0 && iszero(Threads.atomic_add!(COUNT, 1) % k) && yield()
        return nothing
    end
    YF(a::YF) = a
    Base.convert(::Type{YF}, a::Real) = YF(Float64(a))
    Base.convert(::Type{YF}, a::YF) = a
    Base.promote_rule(::Type{YF}, ::Type{<:Real}) = YF
    Base.Float64(a::YF) = a.x
    Base.AbstractFloat(a::YF) = a
    Base.float(::Type{YF}) = YF
    for op in (:+, :-, :*, :/)
        @eval Base.$op(a::YF, b::YF) = (maybe_yield(); YF($op(a.x, b.x)))
    end
    for op in (:-, :abs, :sqrt, :abs2, :inv, :conj, :real, :sign)
        @eval Base.$op(a::YF) = YF($op(a.x))
    end
    for op in (:<, :<=, :(==), :isless)
        @eval Base.$op(a::YF, b::YF) = $op(a.x, b.x)
    end
    for op in (:isnan, :isfinite, :isinf, :iszero, :isone, :signbit)
        @eval Base.$op(a::YF) = $op(a.x)
    end
    for op in (:zero, :one, :eps, :floatmin, :floatmax)
        @eval Base.$op(::Type{YF}) = YF($op(Float64))
    end
    Base.eps(a::YF) = YF(eps(a.x))
    Base.hypot(a::YF, b::YF) = YF(hypot(a.x, b.x))
    Base.copysign(a::YF, b::YF) = YF(copysign(a.x, b.x))
    Base.:^(a::YF, n::Integer) = YF(a.x^n)
    Base.:^(a::YF, b::YF) = YF(a.x^b.x)
    Base.exponent(a::YF) = exponent(a.x)
    Base.ldexp(a::YF, n::Integer) = YF(ldexp(a.x, n))
    Base.precision(::Type{YF}) = 53
end

@testitem "arena: an element type whose operators yield, beside Float64 callers" tags = [:checks] setup = [YieldType] begin
    using PureBLAS, Random
    using LinearAlgebra: I
    P = PureBLAS
    YF = YieldType.YF
    bits(a::AbstractArray) = collect(reinterpret(UInt8, vec(copy(a))))
    # One case is a pure function of (routine, element type, n): fresh operands on every run.
    function runcase(name::Symbol, ::Type{T}, n::Int) where {T}
        rng = Xoshiro(n)
        G = randn(rng, n, n); S = T.(G' * G + n * I); B = T.(randn(rng, n, n)); C = T.(randn(rng, n, n))
        if name === :gesvd
            return bits(P.gesvd!(T.(randn(rng, n + 2, n)); want_vectors = false)[1])
        elseif name === :symm
            P.symm!(C, S, B; side = 'L', uplo = 'U', alpha = T(0.5), beta = T(0.25)); return bits(C)
        elseif name === :syrk
            P.syrk!(C, B; uplo = 'L', alpha = T(0.5), beta = T(0.25)); return bits(C)
        elseif name === :potri
            P.potrf!(S; uplo = 'L'); P.potri!(S; uplo = 'L'); return bits(S)
        else
            ip = zeros(Int, n); P.getrf!(S, ip); P.getri!(S, ip); return bits(S)
        end
    end
    nt0 = P.get_num_threads()
    P.set_num_threads(Threads.nthreads())
    cases = vcat(
        [(name, YF, n) for name in (:gesvd, :symm, :syrk, :potri, :getri) for n in (6, 14, 28)],
        [(name, Float64, n) for name in (:symm, :syrk, :potri, :getri) for n in (48, 256)]
    )
    refs = Dict(c => runcase(c...) for c in cases)          # alone, and without yields
    c0 = YieldType.COUNT[]
    YieldType.EVERY[] = 5
    wrong = Threads.Atomic{Int}(0)
    ntasks = 8
    # Odd tasks may move between threads; even tasks stay on this one.
    # Scratch that another task wrote over can also make a routine throw; that counts as wrong.
    body(t) = for c in shuffle(Xoshiro(t), repeat(cases, 2))
        same = try
            runcase(c...) == refs[c]
        catch
            false
        end
        same || Threads.atomic_add!(wrong, 1)
    end
    tasks = [isodd(t) ? (Threads.@spawn body(t)) : (@async body(t)) for t in 1:ntasks]
    foreach(wait, tasks)
    YieldType.EVERY[] = 0
    P.set_num_threads(nt0)
    @test YieldType.COUNT[] - c0 > 100_000        # the yielding arithmetic ran
    @test iszero(wrong[])
end
