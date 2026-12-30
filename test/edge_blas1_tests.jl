# BLAS level 1 edge cases: mixed element types, zero alpha, non-positive increments, non-finite
# values, and dual numbers whose value is zero. Every reference is a naive loop written here.

@testmodule EdgeL1 begin
    # netlib i?amax, verbatim: seed from element 1, strict `>` (a NaN never wins, a tie keeps the first).
    function ref_iamax(mag, x)
        isempty(x) && return 0
        best = mag(x[1]); bi = 1
        for k in 2:length(x)
            if mag(x[k]) > best
                best = mag(x[k]); bi = k
            end
        end
        return bi
    end
    l1(z) = abs(real(z)) + abs(imag(z))
    naive_dot(x, y) = sum(conj(x[i]) * y[i] for i in eachindex(x, y); init = zero(eltype(x)) * zero(eltype(y)))
    bits(x) = reinterpret(UInt8, collect(x))
end

@testitem "edge L1: SME routes decline mixed element types" setup = [EdgeL1] begin
    using PureBLAS, ForwardDiff
    using ForwardDiff: Dual, value, partials
    P = PureBLAS
    n = max(P._SME_DOT_MIN, P._SME_AXPY_MIN)
    x = randn(n)
    ys = (randn(Float32, n), randn(ComplexF64, n), Dual{Nothing}.(randn(n), randn(n)))
    for y in ys
        @test !P._sme_dot_ok(Float64, n, x, y)
        @test !P._sme_axpy_ok(Float64, n, x, y)
    end

    # Float32 `y` as the first half of a longer buffer: the second half must stay untouched.
    yb = randn(Float32, 2n); y0 = copy(yb); y = view(yb, 1:n)
    @test P.dot(x, y) ≈ sum(x[i] * Float64(y0[i]) for i in 1:n)
    P.axpy!(y, 2.0, x)
    @test yb[1:n] == Float32.(muladd.(2.0, x, y0[1:n]))
    @test yb[(n + 1):end] == y0[(n + 1):end]

    yc = randn(ComplexF64, n); yc0 = copy(yc)
    @test P.dot(x, yc) ≈ EdgeL1.naive_dot(x, yc0)
    P.axpy!(yc, 2.0, x)
    @test yc ≈ yc0 .+ 2.0 .* x
    @test imag.(yc) == imag.(yc0)

    yd = Dual{Nothing}.(randn(n), randn(n)); yd0 = copy(yd)
    d = P.dot(x, yd)
    @test value(d) ≈ sum(x .* value.(yd0))
    @test partials(d, 1) ≈ sum(x .* partials.(yd0, 1))
    P.axpy!(yd, 0.75, x)
    @test value.(yd) ≈ value.(yd0) .+ 0.75 .* x
    @test partials.(yd, 1) == partials.(yd0, 1)
end

@testitem "edge L1: mixed real/complex and Float64/Float32 operands" setup = [EdgeL1] begin
    using PureBLAS
    P = PureBLAS
    for n in (0, 1, 7, 64, 300)
        x = randn(n); yc = randn(ComplexF64, n); y32 = randn(Float32, n)
        @test P.dot(x, yc) ≈ EdgeL1.naive_dot(x, yc)
        @test P.dot(yc, x) ≈ EdgeL1.naive_dot(yc, x)
        @test P.dotu(yc, x) ≈ EdgeL1.naive_dot(conj.(yc), x)
        @test P.dot(x, y32) ≈ EdgeL1.naive_dot(x, Float64.(y32))
        y = copy(yc); P.axpy!(y, 1.5, x)
        @test y ≈ yc .+ 1.5 .* x
        y = copy(yc); P.axpy!(y, 1.5 - 2.0im, x)
        @test y ≈ yc .+ (1.5 - 2.0im) .* x
        y = copy(y32); P.axpy!(y, 0.5, x)
        @test y ≈ y32 .+ Float32.(0.5 .* x)
    end
end

@testitem "edge L1: axpy with alpha exactly zero does not read x" setup = [EdgeL1] begin
    using PureBLAS, ForwardDiff
    using ForwardDiff: Dual, value, partials
    P = PureBLAS
    for T in (Float32, Float64, ComplexF32, ComplexF64), n in (1, 3, 200)
        x = fill(T(NaN), n); x[1] = T(Inf)
        y = randn(T, n); y[end] = -zero(T); y0 = copy(y)
        P.axpy!(y, zero(T), x)
        @test EdgeL1.bits(y) == EdgeL1.bits(y0)
        P.axpy!(y, 0, x)
        @test EdgeL1.bits(y) == EdgeL1.bits(y0)
        # Low-level entry, non-unit and negative increments.
        xs = fill(T(NaN), 2n); ys = randn(T, 3n); ys0 = copy(ys)
        P._axpy!(n, zero(T), xs, 2, ys, 3)
        @test EdgeL1.bits(ys) == EdgeL1.bits(ys0)
        P._axpy!(n, zero(T), xs, -2, ys, -3)
        @test EdgeL1.bits(ys) == EdgeL1.bits(ys0)
        # Views with a row step.
        yv = view(ys, 1:3:(3n)); xv = view(xs, 1:2:(2n))
        P.axpy!(yv, zero(T), xv)
        @test EdgeL1.bits(ys) == EdgeL1.bits(ys0)
    end
    # A dual alpha with value 0 and a nonzero partial is not a zero: it moves y's partials.
    for n in (1, 5, 67)
        xv = randn(n)
        x = Dual{Nothing}.(xv, randn(n)); y = Dual{Nothing}.(randn(n), randn(n)); y0 = copy(y)
        P.axpy!(y, Dual{Nothing}(0.0, 1.0), x)
        @test value.(y) == value.(y0)
        @test partials.(y, 1) ≈ partials.(y0, 1) .+ xv
        # A real zero alpha on dual vectors is exact: nothing changes, whatever x holds.
        xn = Dual{Nothing}.(fill(NaN, n), fill(Inf, n)); y1 = copy(y0)
        P.axpy!(y1, 0.0, xn)
        @test value.(y1) == value.(y0)
        @test partials.(y1, 1) == partials.(y0, 1)
    end
end

@testitem "edge L1: asum and iamax return 0 for incx < 1" begin
    using PureBLAS
    P = PureBLAS
    for T in (Float32, Float64, ComplexF32, ComplexF64), incx in (0, -1, -2)
        x = randn(T, 12)
        @test iszero(P._asum(3, x, incx))
        @test P._asum(3, x, incx) isa real(T)
        @test iszero(P._iamax(3, x, incx))
        GC.@preserve x begin
            @test iszero(P._asum(3, pointer(x), incx))
            @test iszero(P._iamax(3, pointer(x), incx))
        end
    end
end

@testitem "edge L1: zero-imaginary complex alpha gives the same result at every stride" begin
    using PureBLAS
    P = PureBLAS
    for T in (Float32, Float64)
        C = Complex{T}
        a = C(2, 0)
        z = C(1, Inf)
        # scal: unit stride, stride 2, and a view with a step.
        x1 = [z]; P._scal!(1, a, x1, 1)
        x2 = [z, C(9, 9)]; P._scal!(1, a, x2, 2)
        x3 = [z, C(9, 9), z]; P.scal!(a, view(x3, 1:2:3))
        @test isequal(x1[1], C(2, Inf))
        @test isequal(x2[1], x1[1]) && x2[2] == C(9, 9)
        @test isequal(x3[1], x1[1]) && isequal(x3[3], x1[1]) && x3[2] == C(9, 9)
        # axpy
        y1 = [C(1, 1)]; P._axpy!(1, a, [z], 1, y1, 1)
        y2 = [C(1, 1), C(7, 7)]; P._axpy!(1, a, [z, z], 2, y2, 2)
        @test isequal(y1[1], C(3, Inf))
        @test isequal(y2[1], y1[1]) && y2[2] == C(7, 7)
        # Longer vectors with finite data: strided and unit-stride agree with each other.
        for n in (5, 70)
            x = randn(C, n); xs = zeros(C, 2n); xs[1:2:end] .= x
            P.scal!(a, x); P._scal!(n, a, xs, 2)
            @test xs[1:2:end] == x
            @test all(iszero, xs[2:2:end])
        end
    end
end

@testitem "edge L1: complex iamax, NaN and tie semantics" setup = [EdgeL1] begin
    using PureBLAS
    P = PureBLAS
    for T in (Float32, Float64)
        C = Complex{T}; W = P._vwidth(T)
        for n in (1, 2, 5, 4W - 1, 4W, 4W + 1, 8W + 3, 16W + 5, 300)
            cases = Vector{C}[]
            z = randn(C, n); push!(cases, copy(z))
            # NaN in one component of an element, at several positions.
            for k in unique((1, 2, n ÷ 2 + 1, n))
                k <= n || continue
                for nanz in (C(NaN, 1), C(1, NaN), C(NaN, NaN))
                    w = copy(z); w[k] = nanz; push!(cases, w)
                end
            end
            # Ties: the maximum repeated at pairs of positions drawn from the block boundaries.
            pos = unique(clamp.((1, 2, W, W + 1, 2W + 1, 4W, 4W + 1, n - 1, n), 1, n))
            for i in pos, j in pos
                i < j || continue
                w = copy(z); w[i] = C(50, 50); w[j] = C(-100, 0); push!(cases, w)
                w = copy(z); w[i] = C(0, 100); w[j] = C(100, 0); w[1] = C(NaN, 0); push!(cases, w)
            end
            push!(cases, fill(C(1, -1), n))            # every element ties
            for w in cases
                r = EdgeL1.ref_iamax(EdgeL1.l1, w)
                @test P.iamax(w) == r
                @test (GC.@preserve w P._iamax(n, pointer(w), 1)) == r
                ws = zeros(C, 2n); ws[1:2:end] .= w
                @test P.iamax(view(ws, 1:2:(2n))) == r
            end
        end
    end
end

@testitem "edge L1 dual: nrm2 with zero values" begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    using ForwardDiff: Dual, value, partials
    P = PureBLAS
    # Three partials (the generic loop), a zero in every position.
    for x in ([0.0, 3.0, 4.0], [3.0, 0.0, 4.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0], [0.0, 3.0])
        g = ForwardDiff.gradient(P.nrm2, x)
        @test g ≈ x ./ norm(x)
        # Second derivative: nested duals, where a zero value still carries curvature.
        H = ForwardDiff.hessian(P.nrm2, x)
        r = norm(x)
        @test H ≈ (I - x * x' / r^2) / r
    end
    @test !any(isnan, ForwardDiff.gradient(P.nrm2, zeros(3)))
    # One partial: the dense pair path, a strided view, and both value types.
    for V in (Float64, Float32), n in (2, 3, 9, 70)
        v = V.(collect(1:n)); v[1] = 0; n > 2 && (v[n ÷ 2 + 1] = 0)
        p = V.(randn(n))
        x = Dual{Nothing}.(v, p)
        want = sum(v .* p) / norm(v)
        r = P.nrm2(x)
        @test value(r) ≈ norm(v)
        @test partials(r, 1) ≈ want
        xs = fill(Dual{Nothing}(V(NaN), V(NaN)), 2n); xs[1:2:end] .= x
        rs = P.nrm2(view(xs, 1:2:(2n)))
        @test value(rs) ≈ norm(v)
        @test partials(rs, 1) ≈ want
        # Every value zero: the norm is 0 and nothing is NaN.
        z = Dual{Nothing}.(zeros(V, n), p)
        for r0 in (P.nrm2(z), P.nrm2(view(z, 1:1:n)), P.nrm2(view(z, n:-1:1)))
            @test iszero(value(r0))
            @test !isnan(partials(r0, 1))
        end
    end
end

@testitem "edge L1 dual: nrm2 keeps a NaN value" begin
    using PureBLAS, ForwardDiff
    using ForwardDiff: Dual, value
    P = PureBLAS
    for V in (Float64, Float32), n in (1, 3, 300)
        x = Dual{Nothing}.(fill(V(NaN), n), V.(randn(n)))
        @test isnan(value(P.nrm2(x)))
        @test isnan(value(P.nrm2(view(x, 1:1:n))))
        if n > 1
            x[2] = Dual{Nothing}(zero(V), one(V))          # zeros mixed in
            @test isnan(value(P.nrm2(x)))
            y = Dual{Nothing}.(zeros(V, n), ones(V, n)); y[n] = Dual{Nothing}(V(NaN), one(V))
            @test isnan(value(P.nrm2(y)))
        end
    end
end

@testitem "edge L1 dual: a dual alpha keeps an Inf value in every position" begin
    using PureBLAS, ForwardDiff
    using ForwardDiff: Dual, value, partials
    P = PureBLAS
    for V in (Float64, Float32)
        W = P._vwidth(V)
        # Lengths with an empty and a nonempty scalar tail, below and above one unrolled step, and
        # past L1 and L2 so every axpy arm runs.
        ns = (1, W, W + 1, 4W + 3, 8W + 1, P._L1_BYTES ÷ sizeof(V), P._L2_BYTES ÷ sizeof(V) + 3)
        for n in ns
            xv = V.(randn(n)); xp = V.(randn(n))
            xv[[1, (n + 1) ÷ 2, n]] .= V(Inf)
            n > 2 && (xv[2] = -zero(V))
            a = Dual{Nothing}(V(2), V(1))
            x = Dual{Nothing}.(xv, xp)
            r = copy(x); P.scal!(a, r)
            @test value.(r) == V(2) .* xv
            @test signbit.(value.(r)) == signbit.(xv)
            @test all(isapprox.(partials.(r, 1), V(2) .* xp .+ xv; nans = true))
            y0 = Dual{Nothing}.(V.(randn(n)), V.(randn(n)))
            y = copy(y0); P.axpy!(y, a, x)
            @test all(isapprox.(value.(y), value.(y0) .+ V(2) .* xv; nans = true))
            @test !any(isnan, value.(y))
            @test all(isapprox.(partials.(y, 1), partials.(y0, 1) .+ V(2) .* xp .+ xv; nans = true))
        end
    end
end

@testitem "edge L1 dual: iamax compares values only, nested and complex" begin
    using PureBLAS, ForwardDiff
    using ForwardDiff: Dual
    P = PureBLAS
    D = Dual{Nothing}
    z0 = D(0.0, 0.0)
    nested = [D(D(3.0, -5.0), z0), D(D(3.0, 1.0), z0), D(D(-3.0, 9.0), z0)]
    @test P.iamax(nested) == 1
    @test P.iamax(reverse(nested)) == 1
    cplx = [Complex(D(3.0, -5.0), z0), Complex(D(2.0, 9.0), D(-1.0, -7.0)), Complex(D(4.0, 0.0), z0)]
    @test P.iamax(cplx) == 3
    @test P.iamax(cplx[1:2]) == 1
    # Three partials: a tie on the value is the first occurrence whatever the partials say.
    x3 = [D(2.0, 0.0, 0.0, 0.0), D(-2.0, 9.0, 9.0, 9.0), D(1.0, 0.0, 0.0, 0.0)]
    @test P.iamax(x3) == 1
end

@testitem "edge L1 dual: strided views and mixed real/dual operands" begin
    using PureBLAS, ForwardDiff
    using ForwardDiff: Dual, value, partials
    P = PureBLAS
    same(a, b) = isapprox(value(a), value(b)) && isapprox(collect(partials(a)), collect(partials(b)))
    mk1(n) = Dual{Nothing}.(randn(n), randn(n))
    mk3(n) = [Dual{Nothing}(randn(), randn(), randn(), randn()) for _ in 1:n]
    for mk in (mk1, mk3), n in (1, 6, 67)
        buf = mk(2n); buf0 = copy(buf)
        xv = view(buf, 1:2:(2n)); x = collect(xv)
        y = mk(n); c = randn(n)
        a = mk(1)[1]
        # Reductions on a view equal the same call on its dense copy.
        @test same(P.nrm2(xv), P.nrm2(x))
        @test same(P.asum(xv), P.asum(x))
        @test P.iamax(xv) == P.iamax(x)
        @test same(P.dot(xv, y), sum(x .* y))
        @test same(P.dot(c, xv), sum(c .* x))
        @test same(P.dot(xv, c), sum(x .* c))
        @test same(P.dot(c, x), sum(c .* x))
        # Updates through a view change only the view's elements.
        P.scal!(a, xv)
        @test all(same.(buf[1:2:end], a .* x))
        @test buf[2:2:end] == buf0[2:2:end]
        buf .= buf0
        P.axpy!(xv, a, y)
        @test all(same.(buf[1:2:end], x .+ a .* y))
        @test buf[2:2:end] == buf0[2:2:end]
        buf .= buf0
        P.axpy!(xv, 0.75, c)                        # real x into a dual view
        @test all(same.(buf[1:2:end], x .+ 0.75 .* c))
        @test buf[2:2:end] == buf0[2:2:end]
        yd = copy(y); P.axpy!(yd, 0.75, c)          # real x into a dense dual y
        @test all(same.(yd, y .+ 0.75 .* c))
        # Zero-valued elements with nonzero partials go through the reductions like any other.
        xz = copy(x); xz[1] = x[1] - value(x[1])
        @test same(P.dot(xz, y), sum(xz .* y))
        @test same(P.dot(c, xz), sum(c .* xz))
    end
end

@testitem "edge: tune's idle wait reads no OS file" begin
    using PureBLAS
    src = read(joinpath(pkgdir(PureBLAS), "src", "tune.jl"), String)
    @test !occursin("/proc/", src)
    @test !occursin("/sys/", src)
    # A threshold nothing can exceed returns at once, on every OS.
    @test isnothing(PureBLAS._wait_idle(below = Inf, maxsecs = 1))
end
