@testmodule L2Oracle begin
    using LinearAlgebra
    export l2err, l2tol
    l2err(a, b) = norm(a .- b) / max(norm(b), eps(Float64))
    l2tol(::Type{T}) where {T} = T <: Union{Float32, ComplexF32} ? 1.0e-3 : 1.0e-10
end

@testitem "gemv vs OpenBLAS" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    @testset "$T $tr m=$m n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            tr in ('N', 'T', 'C'), m in (1, 5, 16, 17, 40), n in (1, 7, 16, 33)

        A = randn(T, m, n)
        xlen = tr == 'N' ? n : m; ylen = tr == 'N' ? m : n
        x = randn(T, xlen); y0 = randn(T, ylen)
        for (al, be) in ((one(T), zero(T)), (T(0.7), T(1.3)), (zero(T), T(2)))
            yref = copy(y0); B.gemv!(tr, al, A, x, be, yref)
            yp = copy(y0); PureBLAS.gemv!(yp, A, x; alpha = al, beta = be, trans = tr)
            @test l2err(yp, yref) < l2tol(T)
        end
    end
end

# REGRESSION. Complex gemv trans='T'/'C' threw a MethodError for every A LARGER THAN L2 on any box
# where `_cgemvt_fits(8, true)` holds -- i.e. by default on AVX-512, not as a rare tuner outcome.
# `_gemv_tc_cmplx!` dispatched `_gemv_tc_run!(..., Val(NC), Val(HALF), Val(_GEMVT_U), Val(_GEMVT_PF))`,
# but U and PF are knobs of the REAL blocked kernel: the complex block kernel takes only (NC, CJ, HALF)
# and no such `_gemv_tc_run!` method has ever existed. Live since 2026-08-08 (cfa09a4 added U to these
# call sites, a411e57 added PF) and invisible to the suite because every existing gemv case is at most
# 40x33 -- comfortably L2-resident, so the ladder never left its first branch. The tuner's own harness
# calls the 10-arg form, so it did not trip either. Found only when a full fleet sweep dropped
# zgemvT/zgemvC out of the cache entirely.
# The size here is DERIVED from the detected L2 so the test stays past the branch on every box.
@testitem "gemv complex T/C past L2 (tuner arm dispatch)" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    @testset "$T $tr" for T in (ComplexF32, ComplexF64), tr in ('T', 'C')
        n = max(64, ceil(Int, sqrt(2 * PureBLAS._L2_BYTES / sizeof(T))))   # A is ~2x L2 => past the split
        @test n * n * sizeof(T) > PureBLAS._L2_BYTES                        # the branch is actually taken
        A = randn(T, n, n); x = randn(T, n); y0 = randn(T, n)
        for (al, be) in ((one(T), zero(T)), (T(0.7), T(1.3)))
            yref = copy(y0); B.gemv!(tr, al, A, x, be, yref)
            yp = copy(y0); PureBLAS.gemv!(yp, A, x; alpha = al, beta = be, trans = tr)
            @test l2err(yp, yref) < l2tol(T)
        end
    end
    # Every arm the ladder can dispatch must HAVE a method. This is the invariant the bug violated, and
    # it is checked statically so it holds regardless of which cfg this process's tuner happens to pick.
    @testset "all cfg arms are callable" begin
        T = ComplexF64
        A = randn(T, 4, 4); x = randn(T, 4); y = zeros(T, 4); a = one(T); b = zero(T)
        for (nc, half) in (
                    (8, true), (4, true), (4, false), (2, false),
                    (PureBLAS._CGEMVT_NC, PureBLAS._CGEMVT_HALF),
                ), cj in (false, true)
            @test applicable(PureBLAS._gemv_tc_run!, 4, 4, a, A, x, b, y, Val(cj), Val(nc), Val(half))
        end
    end
end

@testitem "ger (geru/gerc) vs explicit outer product" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    # Oracle is the explicit rank-1 update (LinearAlgebra.BLAS has geru! but not gerc!):
    #   geru: A += α·x·yᵀ (transpose) ;  gerc: A += α·x·yᴴ (adjoint, conjugates y).
    @testset "$T m=$m n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            m in (1, 16, 17, 40), n in (1, 7, 16, 33)

        x = randn(T, m); y = randn(T, n); A0 = randn(T, m, n); al = randn(T)
        Ap = copy(A0); PureBLAS.ger!(al, x, y, Ap)                 # geru
        @test l2err(Ap, A0 .+ al .* (x * transpose(y))) < l2tol(T)
        Ap2 = copy(A0); PureBLAS.ger!(al, x, y, Ap2; conj = true)  # gerc
        @test l2err(Ap2, A0 .+ al .* (x * y')) < l2tol(T)
    end
end

@testitem "gemv beta=0 ignores NaN; allocating gemv == op(A)·x" setup = [L2Oracle] begin
    using PureBLAS
    A = randn(40, 24); x = randn(24); xt = randn(40)
    y = fill(NaN, 40)
    PureBLAS.gemv!(y, A, x; alpha = 1.0, beta = 0.0)
    @test all(isfinite, y) && l2err(y, A * x) < l2tol(Float64)
    @test l2err(PureBLAS.gemv(A, x), A * x) < l2tol(Float64)
    @test l2err(PureBLAS.gemv(A, xt; trans = 'T'), A' * xt) < l2tol(Float64)
end

@testitem "gemv generic path (strided / non-dense)" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    A = randn(50, 30)
    x = @view randn(60)[1:2:end]   # 30-elt strided view → generic path
    y = zeros(50)
    PureBLAS.gemv!(y, A, x; alpha = 2.0, beta = 0.0)
    @test l2err(y, 2.0 .* (A * collect(x))) < l2tol(Float64)
end

# Strided x/y in every BLAS layout the entries accept: a raw buffer plus increment (`_gemv!`, the form
# the C-ABI passes), a strided view natively, and the same view through `activate()`. The oracle is the
# default BLAS on contiguous copies of the logical vectors. Elements of y's buffer between the strided
# entries must survive untouched, and β = 0 must not read y (it holds NaN there). The packed native
# result must equal PureBLAS on the contiguous copies BIT FOR BIT: it runs the same kernel on the same
# values.
@testitem "gemv strided x/y: native, raw increment and activate() vs default BLAS" tags = [:lbt] setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    const P = PureBLAS
    lidx(n, inc) = range(P._start(n, inc); step = inc, length = n)   # BLAS logical element order
    buflen(n, inc) = 1 + (n - 1) * abs(inc)
    cases = Any[]
    for T in (Float32, Float64, ComplexF32, ComplexF64), tr in ('N', 'T', 'C'),
            (m, n) in ((37, 23), (8, 70)), incx in (1, 2, -1, 3), incy in (1, 2, -1, 3),
            (al, be) in ((one(T), zero(T)), (one(T), one(T)), (T(0.7), T(-1.3)), (zero(T), T(1.3)))

        A = randn(T, m, n)
        lx, ly = tr == 'N' ? (n, m) : (m, n)
        xbuf = randn(T, buflen(lx, incx)); ybuf = randn(T, buflen(ly, incy))
        ix = lidx(lx, incx); iy = lidx(ly, incy)
        iszero(be) && (ybuf[iy] .= T(NaN))
        yref = B.gemv!(tr, al, A, xbuf[ix], be, iszero(be) ? zeros(T, ly) : ybuf[iy])
        ycon = P.gemv!(iszero(be) ? zeros(T, ly) : ybuf[iy], A, xbuf[ix]; alpha = al, beta = be, trans = tr)
        push!(cases, (; T, tr, m, n, incx, incy, al, be, A, xbuf, ybuf, ix, iy, yref, ycon))
    end
    check(c, got) = l2err(got[c.iy], c.yref) < l2tol(c.T) &&
        all(i -> i in c.iy || isequal(got[i], c.ybuf[i]), eachindex(got))
    for c in cases
        yv = copy(c.ybuf)
        P.gemv!(view(yv, c.iy), c.A, view(c.xbuf, c.ix); alpha = c.al, beta = c.be, trans = c.tr)
        @test check(c, yv)
        @test reinterpret(UInt8, yv[c.iy]) == reinterpret(UInt8, c.ycon)
        yr = copy(c.ybuf)
        P._gemv!(c.tr != 'N', c.tr == 'C', c.m, c.n, c.al, c.A, c.xbuf, c.incx, c.be, yr, c.incy)
        @test check(c, yr)
    end
    P.activate()
    got = try
        map(cases) do c
            yv = copy(c.ybuf)
            B.gemv!(c.tr, c.al, c.A, view(c.xbuf, c.ix), c.be, view(yv, c.iy))
            yv
        end
    finally
        P.deactivate()
    end
    for (c, yv) in zip(cases, got)
        @test check(c, yv)
    end
end

# req#10 on the packed path: the vector copies come from the arena, so a strided gemv is
# allocation-free from the second call. Shaped like the threaded L2 item: `@allocated` inside a
# function over named arguments, minimum over several windows (the counter is process-wide).
@testitem "gemv strided x/y: allocation-free at steady state" begin
    using PureBLAS
    const P = PureBLAS
    a_view(y, A, x, tr) = @allocated P.gemv!(y, A, x; alpha = 0.75, beta = 2.5, trans = tr)
    a_inc(tr, m, n, A, x, incx, y, incy) = @allocated P._gemv!(tr, false, m, n, 0.75, A, x, incx, 2.5, y, incy)
    for T in (Float32, Float64, ComplexF64), tr in ('N', 'T')
        m, n = 300, 200
        A = randn(T, m, n)
        lx, ly = tr == 'N' ? (n, m) : (m, n)
        xb = randn(T, 2lx); yb = randn(T, 3ly)
        xv = view(xb, 1:2:2lx); yv = view(yb, 3ly:-3:1)
        for _ in 1:2
            P.gemv!(yv, A, xv; alpha = 0.75, beta = 2.5, trans = tr)
            P._gemv!(tr != 'N', false, m, n, 0.75, A, xb, -2, 2.5, yb, 3)
        end
        @test minimum(a_view(yv, A, xv, tr) for _ in 1:5) == 0
        @test minimum(a_inc(tr != 'N', m, n, A, xb, -2, yb, 3) for _ in 1:5) == 0
    end
end

@testitem "gemv/ger AD-traceable (ForwardDiff)" begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    A = randn(8, 5); x = randn(5); dx = randn(5)
    @test ForwardDiff.derivative(t -> sum(PureBLAS.gemv(A, x .+ t .* dx)), 0.0) ≈ sum(A * dx)
    # ger: d/dt sum(α·x·(y+t·dy)ᵀ) = α·(Σxᵢ)(Σdyⱼ)
    xx = randn(8); y = randn(7); dy = randn(7); a = 1.3
    h(t) = (M = zeros(typeof(t), 8, 7); PureBLAS.ger!(a, xx, y .+ t .* dy, M); sum(M))
    @test ForwardDiff.derivative(h, 0.0) ≈ a * sum(xx) * sum(dy)
end

# WHICH BOUNDS-CHECK MODE THIS RUN IS IN, stated out loud rather than assumed.
#
# Several of this package's correctness guarantees are `@boundscheck`-shaped — `_seg`, `_stc!`,
# `_vstc!`, `_seg_check` — and they are COMPILED OUT unless julia runs with `--check-bounds=yes`. A
# suite that passes with them off is silent about exactly the faults they exist to catch: a gbmv-N
# fallback describing its banded store at the wrong height passed 478/478 both before and after the
# missing method was added, twice, because nothing in the log said which mode was in force.
#
# `Pkg.test()` here does NOT pass the flag (measured: `check_bounds == 0` inside the test process), so
# the honest local invocation is
#     Pkg.test(julia_args = ["--check-bounds=yes"])
# and this item is how a reader of the log knows which one was used. `PUREBLAS_REQUIRE_CHECKED=1` turns
# the report into a demand, which is what CI sets.
# Tagged `:checks` so it rides with the strict-guarantee job, which is the one whose items the flag
# actually governs — an untagged item is filtered OUT of that group, which is how the first version of
# this witness printed nothing at all.
@testitem "bounds-check mode is on the record" tags = [:checks] begin
    cb = Base.JLOptions().check_bounds
    @info "bounds-check mode" check_bounds = cb mode = (cb == 1 ? "yes" : cb == 2 ? "no" : "auto (compiled out)")
    # A demand where it is set, a report everywhere else — and visibly so, rather than an assertion
    # that looks like a gate and is not one.
    @test get(ENV, "PUREBLAS_REQUIRE_CHECKED", "0") != "1" || cb == 1
end

@testitem "gemv/ger dimension mismatch is caught" begin
    using PureBLAS
    @test_throws DimensionMismatch PureBLAS.gemv!(zeros(3), zeros(3, 4), zeros(3))
    @test_throws DimensionMismatch PureBLAS.ger!(1.0, zeros(3), zeros(4), zeros(3, 5))
end

@testitem "symv vs Symmetric·x" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    # THE LARGE SIZES ARE NOT REDUNDANT. Past `_L1_MT_MIN` bytes of triangle, `_symv_nblk` returns a
    # column-block grid and symv runs the blocked-and-folded form on EVERY path, one thread included —
    # new arithmetic, with a private notepad per block folded in block order. Below that it runs the
    # unblocked sweep. With only small sizes here the blocked form had no oracle at all: the threading
    # tests compare it against the serial blocked form, which is itself.
    #
    # `_L1_MT_MIN` is `4 * _L1_BYTES`, so the entry size is per box (48 KiB L1 ⇒ Float32 needs n ≥ 314).
    # 320 clears it for every element type on every box in the fleet; 333 adds a ragged tail that is not
    # a whole number of blocks; 200 puts the grid in a regime where the cover leaves trailing blocks
    # EMPTY on a 32 KiB-L1 box, which is a different path through `_symv_cols`.
    @testset "$T uplo=$ul n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            ul in ('U', 'L'), n in (1, 5, 16, 17, 40, 200, 320, 333)

        A = randn(T, n, n); x = randn(T, n); y0 = randn(T, n)
        S = Symmetric(A, ul == 'U' ? :U : :L)   # oracle reads the same triangle PureBLAS does
        for (al, be) in ((one(T), zero(T)), (T(0.7), T(1.3)), (zero(T), T(2)))
            yp = copy(y0); PureBLAS.symv!(yp, A, x; uplo = ul, alpha = al, beta = be)
            @test l2err(yp, al .* (S * x) .+ be .* y0) < l2tol(T)
        end
    end
end

@testitem "hemv vs Hermitian·x" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    @testset "$T uplo=$ul n=$n" for T in (ComplexF32, ComplexF64, Float64),
            ul in ('U', 'L'), n in (1, 5, 16, 17, 40)

        A = randn(T, n, n); x = randn(T, n); y0 = randn(T, n)
        H = Hermitian(A, ul == 'U' ? :U : :L)   # Hermitian forces real diagonal — hemv matches
        for (al, be) in ((one(T), zero(T)), (T(0.7), T(1.3)), (zero(T), T(2)))
            yp = copy(y0); PureBLAS.hemv!(yp, A, x; uplo = ul, alpha = al, beta = be)
            @test l2err(yp, al .* (H * x) .+ be .* y0) < l2tol(T)
        end
    end
end

@testitem "symv beta=0 ignores NaN; generic strided path; AD" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    A = randn(40, 40); x = randn(40)
    y = fill(NaN, 40); PureBLAS.symv!(y, A, x; uplo = 'U', alpha = 1.0, beta = 0.0)
    @test all(isfinite, y) && l2err(y, Symmetric(A, :U) * x) < l2tol(Float64)
    xs = @view randn(80)[1:2:end]              # strided x → generic path
    ys = zeros(40); PureBLAS.symv!(ys, A, xs; uplo = 'L', alpha = 2.0, beta = 0.0)
    @test l2err(ys, 2.0 .* (Symmetric(A, :L) * collect(xs))) < l2tol(Float64)
    dx = randn(40)                              # ForwardDiff through symv (generic scalar path)
    @test ForwardDiff.derivative(t -> sum(PureBLAS.symv!(zeros(eltype(t), 40), A, x .+ t .* dx; uplo = 'U')), 0.0) ≈
        sum(Symmetric(A, :U) * dx)
end

@testitem "symv/hemv dimension mismatch is caught" begin
    using PureBLAS
    @test_throws DimensionMismatch PureBLAS.symv!(zeros(3), zeros(3, 4), zeros(3))
    @test_throws DimensionMismatch PureBLAS.hemv!(zeros(3), zeros(4, 4), zeros(3))
end

@testitem "trmv vs OpenBLAS" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    @testset "$T $ul$tr$dg n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            ul in ('U', 'L'), tr in ('N', 'T', 'C'), dg in ('N', 'U'), n in (1, 5, 16, 17, 40)

        A = randn(T, n, n); x0 = randn(T, n)
        xr = copy(x0); B.trmv!(ul, tr, dg, A, xr)
        xp = copy(x0); PureBLAS.trmv!(A, xp; uplo = ul, trans = tr, diag = dg)
        @test l2err(xp, xr) < l2tol(T)
    end
end

@testitem "trsv vs OpenBLAS" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    @testset "$T $ul$tr$dg n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            ul in ('U', 'L'), tr in ('N', 'T', 'C'), dg in ('N', 'U'),
            # The two n straddling `_TRSV_REG_MAX` are read from the constant, so they keep testing
            # the register kernel's boundary — on both sides of it — if that bound moves. `unique`
            # because the bound currently coincides with a size already in the ladder.
            n in unique((1, 5, PureBLAS._TRSV_REG_MAX, PureBLAS._TRSV_REG_MAX + 1, 16, 17, 40))

        A = randn(T, n, n) ./ T(2n)                       # well-conditioned: near-identity triangle
        for i in 1:n
            A[i, i] = one(T) + abs(real(A[i, i]))
        end
        b = randn(T, n)
        xr = copy(b); B.trsv!(ul, tr, dg, A, xr)
        xp = copy(b); PureBLAS.trsv!(A, xp; uplo = ul, trans = tr, diag = dg)
        @test l2err(xp, xr) < l2tol(T)
    end
end

@testitem "complex trsv/trsm: diagonal whose |d|² is outside the float range" begin
    using PureBLAS, LinearAlgebra
    # 1/d is representable but |d|² underflows (tiny) or overflows (huge), so conj(d)/|d|² gives NaN.
    @testset "$T n=$n" for T in (ComplexF32, ComplexF64), n in (4, 40)
        R = real(T); e = R === Float32 ? 20 : 160
        tiny = T(3 * R(10)^-e, -2 * R(10)^-e); huge = T(3 * R(10)^e, 2 * R(10)^e)
        d = [isodd(j) ? tiny : huge for j in 1:n]
        A = Matrix(Diagonal(d))
        b = T.(1:n) .+ im
        expect = b ./ d
        @testset "trsv $ul$tr" for ul in ('U', 'L'), tr in ('N', 'T', 'C')
            x = copy(b); PureBLAS.trsv!(A, x; uplo = ul, trans = tr, diag = 'N')
            want = tr == 'C' ? b ./ conj.(d) : expect
            @test all(isfinite, x)
            @test maximum(abs.(x .- want) ./ abs.(want)) < 8eps(R)
        end
        @testset "trsm $sd$ul$tr nrhs=$k" for sd in ('L', 'R'), ul in ('U', 'L'), tr in ('N', 'C'), k in (3, 40)
            Bm = sd == 'L' ? repeat(b, 1, k) : repeat(transpose(b), k, 1)
            PureBLAS.trsm!(Bm, A; side = sd, uplo = ul, transA = tr, diag = 'N', alpha = one(T))
            want = tr == 'C' ? b ./ conj.(d) : expect
            W = sd == 'L' ? repeat(want, 1, k) : repeat(transpose(want), k, 1)
            @test all(isfinite, Bm)
            @test maximum(abs.(Bm .- W) ./ abs.(W)) < 8eps(R)
        end
    end
    @testset "gesvx rcond with a 1e-30 pivot, $T" for T in (ComplexF32, ComplexF64)
        n = 6; R = real(T)
        H = Matrix{T}(I, n, n); H[n, n] = T(1.0e-30)
        res = PureBLAS.gesvx!('N', 'N', H, similar(H), zeros(Int64, n), 'N', zeros(R, n), zeros(R, n), ones(T, n, 1))
        @test isfinite(res[3]) && res[3] < eps(R) / 2
    end
end

@testitem "trmv/trsv blocked (large n) vs OpenBLAS" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B   # n > _TRI_NB(=64) exercises the blocked diagonal+gemv path
    @testset "$T $ul$tr$dg n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            ul in ('U', 'L'), tr in ('N', 'T', 'C'), dg in ('N', 'U'), n in (65, 100, 129, 257)

        A = randn(T, n, n); x0 = randn(T, n)
        xr = copy(x0); B.trmv!(ul, tr, dg, A, xr)
        xp = copy(x0); PureBLAS.trmv!(A, xp; uplo = ul, trans = tr, diag = dg)
        @test l2err(xp, xr) < l2tol(T)
        As = randn(T, n, n) ./ T(2n); for i in 1:n
            As[i, i] = one(T) + abs(real(As[i, i]))
        end
        b = randn(T, n)
        br = copy(b); B.trsv!(ul, tr, dg, As, br)
        bp = copy(b); PureBLAS.trsv!(As, bp; uplo = ul, trans = tr, diag = dg)
        @test l2err(bp, br) < l2tol(T)
    end
end

# Both triangles take the fused panel sweep for the T forms from two panels up. Every panel count and
# ragged last panel from there to five panels, and the first size on each side of the register
# block's residency bound, against the substitution of LinearAlgebra.
@testitem "trsv T forms: fused panel sweep for both triangles" begin
    using PureBLAS, LinearAlgebra
    @testset "$T $ul $dg" for T in (Float32, Float64), ul in ('U', 'L'), dg in ('N', 'U')
        nres = findlast(n -> PureBLAS._trsvt_regtri(T, n), 1:3000)
        for n in (16:41..., nres, nres + 1)
            A = randn(T, n, n) ./ T(2n) + I; b = randn(T, n)
            x = PureBLAS.trsv!(A, copy(b); uplo = ul, trans = 'T', diag = dg)
            M = ul == 'U' ? UpperTriangular(A) : LowerTriangular(A)
            dg == 'U' && (M = ul == 'U' ? UnitUpperTriangular(A) : UnitLowerTriangular(A))
            @test isapprox(x, transpose(M) \ b; rtol = 200 * eps(T))
        end
    end
end

# Past a triangle of `_TRMV_F_SWITCH` L3 sizes the N forms take the narrow panel when the leading
# dimension is a multiple of the L1 way size and the wide panel otherwise. The first n past that
# size, once with each kind of leading dimension, against OpenBLAS.
@testitem "trmv N forms past the L3 switch: aliased and plain leading dimension" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    T = Float64
    n = isqrt(2 * PureBLAS._TRMV_F_SWITCH * PureBLAS._L3_BYTES ÷ sizeof(T)) + 1
    way = PureBLAS._L1_WAY_BYTES ÷ sizeof(T)
    if n * n * sizeof(T) > 1 << 29
        @test_skip "L3 of $(PureBLAS._L3_BYTES) bytes puts the switch at n = $n"
    else
        @test (n * (n + 1) ÷ 2) * sizeof(T) > PureBLAS._TRMV_F_SWITCH * PureBLAS._L3_BYTES
        @testset "lda=$lda $ul $dg" for lda in (cld(n, way) * way, cld(n, way) * way + 1), ul in ('U', 'L'), dg in ('N', 'U')
            P = randn(T, lda, n); A = view(P, 1:n, :); x0 = randn(T, n)
            xr = B.trmv!(ul, 'N', dg, Matrix(A), copy(x0))
            xp = PureBLAS.trmv!(A, copy(x0); uplo = ul, trans = 'N', diag = dg)
            @test isapprox(xp, xr; rtol = 1.0e3 * eps(T))
        end
    end
end

# `_trmv_fused_min` is the n below which real trmv takes the unblocked `_trmv_simd!`. Its default is 1:
# the fused sweep at every n, for every element type and cache size.
@testitem "trmv fused-vs-unblocked threshold: the fused sweep at every n" begin
    using PureBLAS
    # Skip under a deliberate override — a forced/pinned sweep must not read as a red suite.
    forced = !isnothing(PureBLAS._TRMV_FUSED_MIN_PREF) || haskey(ENV, "PUREBLAS_FORCE_trmv_fused_min")
    @testset "$T" for T in (Float32, Float64)
        fmin = PureBLAS._trmv_fused_min(T)
        @test forced || fmin == 1
    end
end

@testitem "trmv/trsv strided + round-trip + AD + dim" setup = [L2Oracle] begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    import LinearAlgebra.BLAS as B
    A = randn(20, 20); xfull = randn(40); xs = @view xfull[1:2:end]   # strided → generic path
    xr = collect(xs); B.trmv!('U', 'N', 'N', A, xr)
    PureBLAS.trmv!(A, xs; uplo = 'U')
    @test l2err(collect(xs), xr) < l2tol(Float64)
    # round-trip: trsv ∘ trmv == identity
    L = randn(15, 15); for i in 1:15
        L[i, i] += 15
    end
    xt = randn(15); y = copy(xt)
    PureBLAS.trmv!(L, y; uplo = 'L'); PureBLAS.trsv!(L, y; uplo = 'L')
    @test l2err(y, xt) < 1.0e-9
    # AD through trsv (generic Dual path): d/dt Σ L⁻¹(xt+t·dx) = Σ L⁻¹ dx
    dx = randn(15)
    f(t) = (b = xt .+ t .* dx; PureBLAS.trsv!(L, b; uplo = 'L'); sum(b))
    @test ForwardDiff.derivative(f, 0.0) ≈ sum(LowerTriangular(L) \ dx)
    @test_throws DimensionMismatch PureBLAS.trmv!(zeros(3, 4), zeros(3))
    @test_throws DimensionMismatch PureBLAS.trsv!(zeros(3, 3), zeros(4))
end

# The DRAM ger panel driver only fires at A ≥ L3 (level2.jl:776), so the public ger test (small n) never
# reaches it. Call it directly at every NP with awkward m (masked W-tail) and n (< NP column remainder).
@testitem "ger panel driver (_ger_paneldrv_np) direct: all NP, m-tails + column remainders" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    tol(::Type{T}) where {T} = T <: Float32 ? 1.0f-4 : 1.0e-11
    @testset "T=$T np=$np m=$m n=$n" for T in (Float32, Float64), np in (1, 2, 4, 8),
            m in (1, 7, 16, 31), n in (1, 3, 8, 13)

        α = T(0.7); x = randn(T, m); y = randn(T, n); A0 = randn(T, m, n)
        Ap = copy(A0); PureBLAS._ger_paneldrv_np(m, n, α, x, y, Ap, np)   # A += α·x·yᵀ
        Ar = copy(A0); B.ger!(α, x, y, Ar)                               # OpenBLAS geru oracle
        @test norm(Ap .- Ar) / max(norm(Ar), eps(Float64)) < tol(T)
    end
end

@testitem "complex ger panel np resolves to a Val the kernel implements" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.BLAS as B
    # `_ger_pdc_cj!` strides its panel loop by the RUNTIME np but dispatches a COMPILE-TIME Val, and its
    # `else` arm is Val(8). Any np without an arm (3/5/6/7) therefore advances by np while WRITING 8
    # columns — a heap overwrite past A's last column, reproduced at 4096 stray elements before the
    # 2026-08-16 snap. Unlike the real `_ger_paneldrv_np` (one Val{NP} drives both bound and stride, so
    # every np is safe), the complex driver is only safe on the ladder. Assert the invariant at the
    # single resolution point rather than trusting the measure candidates: the danger case is a hand-set
    # `ger_panel_np` Preference, which no candidate-set reasoning covers.
    @test PureBLAS._cger_np() in (1, 2, 4, 8)

    # The snap itself, over every value any budget or Preference could produce. This is the axis the
    # suite otherwise does not cover: BOTH memory-safety bugs found on 2026-08-16 were reachable only
    # through a NON-DEFAULT knob, and every test here runs at defaults. Testing `_snap_np` directly
    # covers all of them at once without spawning a process per pin.
    # Verified out-of-band with the real env override (PUREBLAS_FORCE_ger_np): 3 -> 2, 5 -> 4, 6 -> 4,
    # 7 -> 4. np=3 is the value that wrote 4096 elements past A before 76ffd06.
    @test all(PureBLAS._snap_np(r) in (1, 2, 4, 8) for r in 1:64)
    @test all(PureBLAS._snap_np(r) <= r for r in 1:64)          # snaps DOWN — stays inside the budget
    @test all(PureBLAS._snap_np(r) == r for r in (1, 2, 4, 8))  # exact on the ladder itself

    tol(::Type{T}) where {T} = T <: Float32 ? 1.0f-4 : 1.0e-11
    @testset "T=$T cj=$cj np=$np m=$m n=$n" for T in (ComplexF32, ComplexF64),
            cj in (false, true), np in (2, 4, 8), m in (1, 7, 16), n in (1, 3, 8, 13)

        α = T(0.7, -0.3); x = randn(T, m); y = randn(T, n); A0 = randn(T, m, n)
        Ap = copy(A0); PureBLAS._ger_paneldrv_cmplx!(m, n, α, x, y, Ap, cj, np)
        Ar = A0 .+ α .* x .* transpose(cj ? conj.(y) : y)   # explicit outer product, as at :60
        @test norm(Ap .- Ar) / max(norm(Ar), eps(Float64)) < tol(real(T))
    end
end

# ── req#11 FOR ger: bitwise reproducibility across thread counts ───────────────────────────────────
#
# ger is the one threaded op whose invariance needs no argument about accumulation order: there is no
# reduction anywhere, every `A[i,j]` is written exactly once, and both route arms fold α into `y[j]`
# before touching `x`, so a column partition cannot change a single bit. The test still earns its
# place, because the things that CAN go wrong are not about arithmetic:
#
#   * a column split that overlaps (a write race) or leaves a gap (a stale element), which is what
#     `_gemm_chunk`'s `_NR` rounding has to get right at the ragged end;
#   * the ROUTE, which is keyed on the A byte count and so moves under a split — bits are safe either
#     way, but the sizes below straddle `_L3_BYTES` deliberately so both arms are exercised;
#   * the lost-claim fallback, which must reach the same arm as the winner's chunks.
#
# Sizes: `n` large enough that `_ger_workers` admits every worker, and an `n` that is NOT a multiple
# of `_NR` so the last chunk is ragged.
@testitem "ger: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X))
        @testset "$T" for T in (Float64, Float32)
            L3 = P._L3_BYTES
            # One shape comfortably inside L3 (the per-column arm) and one past it (the panel arm),
            # each in a square-ish and a ragged-n variant.
            # `s` is the square side whose A is exactly L3, so `s ÷ 2` is a quarter of L3 — safely on
            # the per-column arm — and `s` itself trips the `>= _L3_BYTES` panel predicate. Kept AT
            # the boundary rather than a multiple past it: four copies of a 4x-L3 matrix is half a
            # gigabyte and buys no coverage the boundary shape does not already give.
            mns = let s = isqrt(L3 ÷ sizeof(T))
                ((s ÷ 2, s ÷ 2), (s ÷ 2, s ÷ 2 + 7), (s, s), (s, s + 7))
            end
            @testset "m=$m n=$n" for (m, n) in mns
                A0 = randn(T, m, n)
                x = randn(T, m)
                y = randn(T, n)
                α = T(0.75)                      # NOT a power of two
                P.set_num_threads(1)
                want = (t = copy(A0); P.ger!(α, x, y, t); t)
                for nw in (2, nt)
                    P.set_num_threads(nw)
                    @test bitsame((t = copy(A0); P.ger!(α, x, y, t); t), want)
                end
                P.set_num_threads(1)
            end
        end
    end
end

# The invariant item above passes for a library that ignores every thread it is given, so it needs a
# liveness gate — the same `p.gen` witness the L1 items use — and a concurrent exercise of the
# lost-claim path, which is the branch a worker count can reach that is NOT the happy one.
@testitem "ger: the pool runs, and losing the claim gives the same answer" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @spawn
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        P.set_num_threads(nt)
        p = P._gemm_pool(Float64)
        # AT the L3 boundary, with a ragged `n`: enough to admit every worker and to take the panel
        # arm, while keeping one copy near L3 rather than a multiple of it. The concurrent block
        # below holds `nt + 1` copies live at once, so the per-copy footprint is the binding cost.
        s = isqrt(P._L3_BYTES ÷ sizeof(Float64))
        m, n = s, s + 7
        A0 = randn(m, n); x = randn(m); y = randn(n)
        g0 = @atomic p.gen
        A1 = copy(A0); P.ger!(0.75, x, y, A1)
        @test (@atomic p.gen) != g0                    # the pool was actually dispatched
        P.set_num_threads(1)
        A2 = copy(A0); P.ger!(0.75, x, y, A2)          # serial reference
        @test A1 == A2
        # FORCED LOSS, and it is forced on purpose. Spawning N callers and asserting they all agree
        # passes when the scheduler happens to run them one after another, every caller wins the claim
        # and the fallback never executes — the branch the test exists for. Holding the claim here
        # makes the loss certain, and `_MT_LOST` distinguishes "took the fallback" from "never tried to
        # thread" (the `p.gen` witness cannot: the lost path does not bump it).
        P.set_num_threads(nt)
        lost0 = P._MT_LOST[]
        held = !Threads.atomic_cas!(P._MT_CLAIM, false, true)
        @test held
        local Af
        held && try
            Af = copy(A0); P.ger!(0.75, x, y, Af)
        finally
            P._MT_CLAIM[] = false
        end
        @test P._MT_LOST[] == lost0 + 1
        @test Af == A2
        # CONCURRENT: several callers at once, so all but one LOSE the claim and run the fallback.
        # Every result must equal the serial one, which is what pins the fallback to the same arm.
        # Each task owns its operand (`let`), so no variable is shared across the spawned closures.
        tasks = [
            @spawn (
                let w = copy(A0)
                    P.ger!(0.75, x, y, w); w
                end
            ) for _ in 1:(nt + 1)
        ]
        got = fetch.(tasks)
        @test allunique(objectid.(got))
        for g in got
            @test g == A2
        end
        P.set_num_threads(1)
    end
end

# ── req#11 FOR gemv-N: bitwise reproducibility across thread counts ────────────────────────────────
#
# UNLIKE ger, THIS ONE IS A REAL CORRECTNESS GATE, and the sizes are chosen to make it bite. gemv-N
# splits ROWS, and two of its route decisions are keyed on the A byte count `m * n * sizeof(T)`:
#
#   * `_gemvn_minner() && m*n*sizeof(T) <= _GEMVN_MINNER_MAXA` picks between the minner driver (panel
#     width from `_gemvn_minner_np`) and the old one (a flat `_GEMV_NP`). Different column chunking,
#     so each `y[i]` accumulates its n-chain in a different ORDER.
#   * inside minner, `_gemvn_minner_np` itself flips NARROW/WIDE at `2 * _L2_BYTES` — again a panel
#     width, again the n-chain's grouping.
#
# A row band holds 1/nw of the bytes, so without the `mroute` token a worker flips either predicate
# and returns different bits from the undivided problem. The two "flip" sizes below sit JUST ABOVE
# each threshold, so the whole problem is on one side and every band is on the other — which is
# exactly the case that fails if the token is dropped. The row-block size is there because
# `_gemvn_rowblock_route` must read `mroute`, not a band's own rows, and `_gemvn_rowblock_mr`
# picking a different block height per band must stay bit-neutral.
#
# β is swept because each band pre-scales its OWN rows. Two workers double-scaling, or a band
# skipping the scale, shows up here and nowhere else.
@testitem "gemv-N: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X))
        @testset "$T" for T in (Float64, Float32)
            sz = sizeof(T)
            # Just past `2 * _L2_BYTES` with a modest `n`, so the undivided problem is WIDE and every
            # band is NARROW.
            #
            # THIS SHAPE MUST BE ON THE PANEL ROUTE OR IT COVERS NOTHING: `_gemvn_minner_np` lives on
            # the column-panel path. `n` past `_gemvn_rb()` keeps it off the row-block on every part,
            # and the assertion below says so rather than assuming it.
            n_np = P._gemvn_rb() + 32
            m_np = (5 * P._L2_BYTES) ÷ (2 * n_np * sz)
            @test !P._gemvn_rowblock_route(m_np, n_np, m_np, UInt(0), T)
            # m = 8200, not 8192: a column stride that is a multiple of the L1 way is excluded from
            # rule (c).
            @test P._gemvn_rowblock_route(8200, 8, 8200, UInt(0), T)
            # Just past `_GEMVN_MINNER_MAXA` (= 4·L3), so the undivided problem leaves minner and
            # every band would re-enter it. One allocation of a little over 4·L3 is the price of
            # covering this predicate at all; there is no smaller shape that straddles it.
            n_mx = 1024
            m_mx = (P._GEMVN_MINNER_MAXA ÷ (n_mx * sz)) + 64
            cases = (
                ("rowblock", 8200, 8),                     # n=8 is row-block on every part, rule (c)
                ("np narrow/wide flip", m_np, n_np),
                ("minner/paneldrv flip", m_mx, n_mx),
            )
            @testset "$nm m=$m n=$n" for (nm, m, n) in cases
                A = randn(T, m, n)
                x = randn(T, n)
                y0 = randn(T, m)
                α = T(0.75)                                  # NOT a power of two
                @testset "beta=$β" for β in (zero(T), one(T), T(2.5))
                    P.set_num_threads(1)
                    want = (t = copy(y0); P.gemv!(t, A, x; alpha = α, beta = β); t)
                    for nw in (2, nt)
                        P.set_num_threads(nw)
                        @test bitsame((t = copy(y0); P.gemv!(t, A, x; alpha = α, beta = β); t), want)
                    end
                    P.set_num_threads(1)
                end
            end
        end
    end
end

# Liveness plus the lost-claim path, as for ger. The extra assertion here is that `trmv` must NOT
# reach the pool: `_tri_scat!` calls `_gemv_n_paneldrv!` directly precisely so the `_TRMV_ACC*` and
# `_TRSV_*` per-thread owners in `test/perthread_lint_baseline.txt` stay un-forked, and that
# justification is now load-bearing rather than incidental.
@testitem "gemv-N: the pool runs, trmv stays out of it, and losing the claim agrees" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @spawn
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        n = 512
        ran(p, f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)
        # BOTH TYPES, because an SME-ELIGIBLE CALL MUST DECLINE THE POOL and the assertion is on the
        # ROUTE rather than on the pool always winning: `_gemv!` reaches the SME kernel before the
        # thread seam, deliberately — the matrix unit is shared by the cluster, so splitting a call
        # that could own it trades one fast engine for several slow ones. There is no SME gemv for
        # Float32, which is what keeps the pool, the trmv exclusion and the lost-claim path below
        # covered on SME hardware; off it both predicates are false and both types thread, which is
        # the arrangement CI sees.
        @testset "$T" for T in (Float64, Float32)
            P.set_num_threads(nt)
            p = P._gemm_pool(T)
            # SIZE FROM THE FLOOR THAT GATES THREADING: `_gemvn_workers` admits workers only once A
            # clears `_L1_MT_MIN` bytes, that floor scales with the machine, and a Float32 A of the
            # same shape carries half the bytes. The worker-count assertion is the fail-fast — a
            # shape that stops admitting workers says so instead of making the next line vacuous.
            m = max(8192, 2 * cld(P._L1_MT_MIN, n * sizeof(T)))
            A = randn(T, m, n); x = randn(T, n); y0 = randn(T, m)
            α = T(0.75); β = T(2.5)
            @test P._gemvn_workers(m, n, T) > 1
            sme = P._sme_gemv_eligible(T, m, n, false, false, A, x, y0, 1, 1, β)
            @test ran(p, () -> P.gemv!(copy(y0), A, x; alpha = α, beta = β)) == !sme
            # trmv-N over a matrix big enough that a threaded gemv-N WOULD have been admitted. It
            # threads through its own job kind, and only below `_TRMV_SME_MIN`: above it the call
            # takes `_trmv_split!`, which holds `_TRMV_ACC*` and never forks.
            Tri = randn(T, 2048, 2048) + 2048I
            v = randn(T, 2048)
            @test ran(p, () -> P.trmv!(Tri, copy(v))) == (2048 < P._TRMV_SME_MIN)
            y1 = copy(y0); P.gemv!(y1, A, x; alpha = α, beta = β)
            P.set_num_threads(1)
            y2 = copy(y0); P.gemv!(y2, A, x; alpha = α, beta = β)
            @test y1 == y2
            P.set_num_threads(nt)
            # FORCE THE LOSS rather than hoping for it — see the ger item. Skipped where the SME arm
            # owns the call: it returns before the thread seam, so there is no claim to lose and
            # `_MT_LOST` would not move.
            if !sme
                lost0 = P._MT_LOST[]
                held = !Threads.atomic_cas!(P._MT_CLAIM, false, true)
                @test held
                local yf
                held && try
                    yf = copy(y0); P.gemv!(yf, A, x; alpha = α, beta = β)
                finally
                    P._MT_CLAIM[] = false
                end
                @test P._MT_LOST[] == lost0 + 1
                @test yf == y2
            end
            # CONCURRENT: all but one caller loses the claim and runs the fallback, which must reach
            # the same route as the winner's chunks.
            # Each task owns its operand (`let`), so no variable is shared across the spawned closures.
            tasks = [
                @spawn (
                    let w = copy(y0)
                        P.gemv!(w, A, x; alpha = α, beta = β); w
                    end
                ) for _ in 1:(2 * nt)
            ]
            got = fetch.(tasks)
            @test allunique(objectid.(got))
            for g in got
                @test g == y2
            end
        end
        P.set_num_threads(1)
    end
end

# ── req#11 FOR gemv-T: bitwise reproducibility across thread counts ────────────────────────────────
#
# The mirror of the gemv-N item. gemv-T splits COLUMNS, and two decisions read the A byte count that a
# column split shrinks:
#
#   * `_gemvt_perscan` — `m*n*sizeof(T) > _GEMVT_PERCOL_AMIN` chooses per-column over NC-blocked, and
#     the two reduce each `y[j]` by different arithmetic, not merely at a different speed;
#   * `_gemvt_deep` — `m*n*sizeof(T) <= _L2_BYTES` switches the ACCUMULATOR COUNT
#     (`_GEMVT_NC_DEEP`/`_GEMVT_U_DEEP`), which is a different fold tree.
#
# The sizes sit JUST ABOVE each threshold so the undivided problem is on one side and every band on
# the other. Both predicates also carry an m-only term (`m*sizeof(T) <= _GEMVT_PERCOL_XMAX`,
# `_gemvt_x_l1_resident(T, m, lda)`) which a column split does not move — so `m` is kept inside those
# bounds, otherwise the case is decided by the m term and the n flip is never reached.
#
# A µarch where `_gemvt_perscan_mode() != 1` makes the first predicate constant, and a pinned
# `gemvt_deep = false` does the same for the second. The item still asserts invariance there; it just
# stops being the test that would catch a dropped token. That is why BOTH are present.
@testitem "gemv-T: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X))
        @testset "$T" for T in (Float64, Float32)
            sz = sizeof(T)
            # Keep m under _GEMVT_PERCOL_XMAX so the perscan decision turns on the n term.
            # THE FLOOR IS `2 * _GEMVT_BAND`, NOT `2 * _NR`. gemv-T's bands are rounded to the column
            # GROUP width its sweep can select, not to the microkernel tile — so below two of those
            # there is one band, no split happens, and the case asserts invariance over a partition
            # that never occurred. `_NR` is 4 on AVX2 Float64 against a 16-column band.
            m_ps = min(4096, P._GEMVT_PERCOL_XMAX ÷ sz)
            n_ps = max(2 * P._GEMVT_BAND, (5 * P._GEMVT_PERCOL_AMIN) ÷ (4 * m_ps * sz))
            # Just past L2, so the undivided problem leaves `_gemvt_deep`'s size branch and every band
            # re-enters it.
            m_dp = 2048
            n_dp = max(2 * P._GEMVT_BAND, (5 * P._L2_BYTES) ÷ (4 * m_dp * sz))
            # 505 rows: columns start mid-line, which selects `_gemvt_half` where the part qualifies.
            m_hw = 505
            n_hw = max(2 * P._GEMVT_BAND, 512)
            # Rows for which 4 columns and x fit L1 and 8 do not, with A on either side of L2: the
            # column count of the deep shape changes there (`_gemvt_deep_wide`).
            m_c4 = (P._L1_BYTES - P._L1_WAY_BYTES) ÷ (7 * sz)
            n_lo = max(2 * P._GEMVT_BAND, P._L2_BYTES ÷ (m_c4 * sz) - 3)
            n_hi = max(2 * P._GEMVT_BAND, P._L2_BYTES ÷ (m_c4 * sz) + 5)
            cases = (
                ("perscan flip", m_ps, n_ps), ("deep flip", m_dp, n_dp), ("deep, misaligned", m_hw, n_hw),
                ("4 columns, A in L2", m_c4, n_lo), ("4-column rows, A past L2", m_c4, n_hi),
            )
            @testset "$nm m=$m n=$n" for (nm, m, n) in cases
                A = randn(T, m, n)
                x = randn(T, m)            # gemv-T consumes m and produces n
                y0 = randn(T, n)
                α = T(0.75)
                @testset "beta=$β" for β in (zero(T), one(T), T(2.5))
                    P.set_num_threads(1)
                    want = (t = copy(y0); P.gemv!(t, A, x; alpha = α, beta = β, trans = 'T'); t)
                    @test want ≈ α * (transpose(A) * x) + β * y0
                    for nw in (2, nt)
                        P.set_num_threads(nw)
                        @test bitsame((t = copy(y0); P.gemv!(t, A, x; alpha = α, beta = β, trans = 'T'); t), want)
                    end
                    P.set_num_threads(1)
                end
            end
        end
    end
end

# Liveness, the trsv exclusion, and the lost-claim path — as for gemv-N. The trsv assertion matters
# MORE here than there: `_tri_scatT!` calls `_gemv_t_simd!` itself, so the thread seam had to go one
# level up into `_gemv!`. If that ever slips back down, this is what notices.
@testitem "gemv-T: the pool runs, trsv-T stays out, and losing the claim agrees" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @spawn
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        n = 1024
        ran(p, f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)
        # BOTH TYPES, for the reason the gemv-N item above states: the SME route is taken before the
        # thread seam, so the pool runs exactly when SME declines the call, and Float32 — which has no
        # SME gemv — is what keeps everything below this line live on SME hardware.
        @testset "$T" for T in (Float64, Float32)
            P.set_num_threads(nt)
            p = P._gemm_pool(T)
            m = max(4096, 2 * cld(P._L1_MT_MIN, n * sizeof(T)))
            A = randn(T, m, n); x = randn(T, m); y0 = randn(T, n)
            α = T(0.75); β = T(2.5)
            @test P._gemvt_workers(m, n, T) > 1
            sme = P._sme_gemvt_eligible(T, m, n, true, false, A, x, y0, 1, 1)
            @test ran(p, () -> P.gemv!(copy(y0), A, x; alpha = α, beta = β, trans = 'T')) == !sme
            # trsv with trans='T' routes through `_tri_scatT!`, which calls `_gemv_t_simd!` directly.
            # It must not reach the pool, or the `_TRSV_*` per-thread owners in
            # test/perthread_lint_baseline.txt lose the justification they are listed under. (trmv-T
            # does take the pool, through its own job kind; see "trmv-T: the pool runs …" below.)
            Tri = randn(T, 2048, 2048) + 2048I
            v = randn(T, 2048)
            @test !ran(p, () -> P.trsv!(Tri, copy(v); trans = 'T'))
            y1 = copy(y0); P.gemv!(y1, A, x; alpha = α, beta = β, trans = 'T')
            P.set_num_threads(1)
            y2 = copy(y0); P.gemv!(y2, A, x; alpha = α, beta = β, trans = 'T')
            @test y1 == y2
            P.set_num_threads(nt)
            # FORCE THE LOSS rather than hoping for it — see the ger item. Skipped under SME for the
            # reason the gemv-N item gives: the call never reaches the claim.
            if !sme
                lost0 = P._MT_LOST[]
                held = !Threads.atomic_cas!(P._MT_CLAIM, false, true)
                @test held
                local yf
                held && try
                    yf = copy(y0); P.gemv!(yf, A, x; alpha = α, beta = β, trans = 'T')
                finally
                    P._MT_CLAIM[] = false
                end
                @test P._MT_LOST[] == lost0 + 1
                @test yf == y2
            end
            # Each task owns its operand (`let`), so no variable is shared across the spawned closures.
            tasks = [
                @spawn (
                    let w = copy(y0)
                        P.gemv!(w, A, x; alpha = α, beta = β, trans = 'T'); w
                    end
                ) for _ in 1:(2 * nt)
            ]
            got = fetch.(tasks)
            @test allunique(objectid.(got))
            for g in got
                @test g == y2
            end
        end
        P.set_num_threads(1)
    end
end

# ── req#11 FOR trmv: bitwise reproducibility across thread counts ──────────────────────────────────
#
# trmv-T splits OUTPUT COLUMNS across the pool, in `_trmvt_g()`-wide groups that need not line up with
# the `_TRI_NB` diagonal blocks, so a worker can hold part of a block. Each column's arithmetic must
# still come from its whole block (the diagonal-block dot and the block's gemv-T route), which is what
# this compares, bit for bit, against one thread. The N forms split rows (`_trmvn_g`-wide groups) and are
# held to the same gate, with their own ladder in "trmv-N: bit-identical …" below. Sizes straddle the
# admission floor (a size the pool declines must also agree, trivially) and include odd n, n not a multiple of `_TRI_NB`, and 629.
@testitem "trmv: bit-identical at every thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X, Y))
        @testset "$T" for T in (Float64, Float32)
            P.set_num_threads(nt)
            nbig = max(629, isqrt(4 * P._L1_MT_MIN ÷ sizeof(T)) + 1)
            @test P._trmvt_workers(63, T) == 1          # below the floor: the serial sweep
            @test P._trmvt_workers(nbig, T) > 1         # above it: the split runs, so the comparison is not vacuous
            for n in (63, 200, 629, 1001, nbig), ul in ('U', 'L'), tr in ('N', 'T', 'C'), dg in ('N', 'U')
                A = randn(T, n, n) + n * I
                x0 = randn(T, n)
                P.set_num_threads(1)
                want = (t = copy(x0); P.trmv!(A, t; uplo = ul, trans = tr, diag = dg); t)
                # strided x takes the generic path at every thread count
                xs0 = randn(T, 2n)
                wants = (t = copy(xs0); P.trmv!(A, view(t, 1:2:(2n)); uplo = ul, trans = tr, diag = dg); t)
                for nw in unique((2, 3, nt))
                    P.set_num_threads(nw)
                    got = (t = copy(x0); P.trmv!(A, t; uplo = ul, trans = tr, diag = dg); t)
                    @test bitsame(got, want)
                    gots = (t = copy(xs0); P.trmv!(A, view(t, 1:2:(2n)); uplo = ul, trans = tr, diag = dg); t)
                    @test bitsame(gots, wants)
                end
            end
        end
        P.set_num_threads(1)
    end
end

# Liveness, the lost-claim path, concurrency, the C-ABI entry and steady-state allocation for the
# threaded trmv-T. `ran` reads the pool's generation counter: it moves only when a job was published.
@testitem "trmv-T: the pool runs, losing the claim agrees" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @spawn
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        ran(p, f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X, Y))
        tmv!(A, x, ul) = P.trmv!(A, x; uplo = ul, trans = 'T')
        @testset "$T $ul" for T in (Float64, Float32), ul in ('U', 'L')
            P.set_num_threads(nt)
            p = P._gemm_pool(T)
            n = max(1024, isqrt(4 * P._L1_MT_MIN ÷ sizeof(T)) + 1)
            A = randn(T, n, n) + n * I; x0 = randn(T, n)
            @test P._trmvt_workers(n, T) > 1
            # An SME-eligible off-diagonal block declines the pool, as gemv-T does.
            sme = P._sme_gemvt_eligible(T, n, n, true, false, A, x0, x0, 1, 1)
            @test ran(p, () -> tmv!(A, copy(x0), ul)) == !sme
            P.set_num_threads(1)
            want = (t = copy(x0); tmv!(A, t, ul); t)
            P.set_num_threads(nt)
            @test bitsame((t = copy(x0); tmv!(A, t, ul); t), want)
            # FORCE THE LOSS: the fallback must run the same column bodies the chunks run.
            if !sme
                lost0 = P._MT_LOST[]
                held = !Threads.atomic_cas!(P._MT_CLAIM, false, true)
                @test held
                local xf
                held && try
                    xf = copy(x0); tmv!(A, xf, ul)
                finally
                    P._MT_CLAIM[] = false
                end
                @test P._MT_LOST[] == lost0 + 1
                @test bitsame(xf, want)
            end
            # Each task owns its operand (`let`), so no variable is shared across the spawned closures.
            tasks = [
                @spawn (
                    let w = copy(x0)
                        tmv!(A, w, ul); w
                    end
                ) for _ in 1:(2 * nt)
            ]
            got = fetch.(tasks)
            @test allunique(objectid.(got))
            for g in got
                @test bitsame(g, want)
            end
            # The C-ABI entry, as LinearAlgebra reaches it after activate().
            xa = copy(x0)
            P.activate()
            ranact = try
                ran(p, () -> BLAS.trmv!(ul, 'T', 'N', A, xa))
            finally
                P.deactivate()
            end
            @test ranact == !sme
            @test bitsame(xa, want)
            # Steady state, threaded: the copy of x is an arena borrow. Minimum over windows, for the
            # reason the L1 threaded allocation item gives (`@allocated` sums every thread).
            xw = copy(x0)
            a_tmv(A, x, ul) = @allocated P.trmv!(A, x; uplo = ul, trans = 'T')
            for warm in 1:2
                a_tmv(A, xw, ul)
                warm == 1 && sleep(0.05)      # second pass wakes the workers from a real park
            end
            @test minimum(a_tmv(A, xw, ul) for _ in 1:8) == 0
        end
        P.set_num_threads(1)
    end
end

# ── trmv-N: rows split across the pool ────────────────────────────────────────────────────────────
# Row i's chain is fixed by the panel grid of `_trmv_fusedF!`, a function of `(n, F)`. The ladder takes
# n from the `_TRI_NB` boundaries, the `_trmvn_g` row-group boundaries and the panel remainder `n mod F`
# (F = 8, and 4 where the triangle is DRAM-served), none of them a square power of two.
@testitem "trmv-N: bit-identical at every thread count, and the ranged kernel at any cut" tags = [:checks] begin
    using PureBLAS, LinearAlgebra, Random
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X, Y))
    # The ranged kernel alone: any partition of the rows, F = 8 and F = 4, reproduces the whole sweep
    # bit for bit and matches the triangular product. Needs no threads.
    @testset "ranged kernel $T F=$F" for T in (Float64, Float32), F in (8, 4)
        for n in (1, 7, 8, 9, 31, 64, 100, 129, 257), up in (true, false), unit in (false, true)
            A = randn(T, n, n); x0 = randn(T, n)
            whole = copy(x0); P._trmv_fusedF!(Val(F), up, unit, n, A, whole)
            Af = up ? triu(A) : tril(A)
            unit && (Af = Af - Diagonal(Af) + I)
            @test isapprox(whole, Af * x0; rtol = 100 * eps(T), atol = 100 * eps(T) * n)
            for _ in 1:8
                cuts = sort!(unique([0; rand(0:n, rand(1:5)); n]))
                out = fill(T(NaN), n)
                for k in 1:(length(cuts) - 1)
                    P._trmv_fusedF!(Val(F), up, unit, n, A, out, x0, cuts[k], cuts[k + 1])
                end
                @test bitsame(out, whole)
            end
        end
    end
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        @testset "threads $T" for T in (Float64, Float32)
            P.set_num_threads(nt)
            nb = P._TRI_NB; g = P._trmvn_g(T)
            nbig = max(629, isqrt(4 * P._L1_MT_MIN ÷ sizeof(T)) + 1)
            @test P._trmvn_workers(nbig, T) > 1         # the split runs, so the comparison is not vacuous
            ladder = unique(sort([nbig, 629, 1001, 1024, nb + 1, 2nb - 1, 2nb + 3, 5nb, nbig + 3, nbig + g + 1]))
            for n in ladder, ul in ('U', 'L'), dg in ('N', 'U')
                n >= P._trmv_fused_min(T) || continue
                A = randn(T, n, n) + n * I; x0 = randn(T, n)
                P.set_num_threads(1)
                want = (t = copy(x0); P.trmv!(A, t; uplo = ul, diag = dg); t)
                for nw in unique((2, 3, nt))
                    P.set_num_threads(nw)
                    got = (t = copy(x0); P.trmv!(A, t; uplo = ul, diag = dg); t)
                    @test bitsame(got, want)
                end
            end
        end
        P.set_num_threads(1)
    end
end

# Liveness (the pool really ran), the lost-claim path, concurrency, the C-ABI entry and steady-state
# allocation for the threaded trmv-N.
@testitem "trmv-N: the pool runs, losing the claim agrees" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @spawn
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        ran(p, f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X, Y))
        nmv!(A, x, ul, dg) = P.trmv!(A, x; uplo = ul, diag = dg)
        @testset "$T $ul $dg" for T in (Float64, Float32), ul in ('U', 'L'), dg in ('N', 'U')
            P.set_num_threads(nt)
            p = P._gemm_pool(T)
            n = max(1024, isqrt(4 * P._L1_MT_MIN ÷ sizeof(T)) + 1)
            A = randn(T, n, n) + n * I; x0 = randn(T, n)
            @test P._trmvn_workers(n, T) > 1
            # From `_TRMV_SME_MIN` up the N form runs as two sweeps on the calling thread, its cover
            # on the matrix unit for Float64, and forks no task. That floor is finite only where the
            # matrix unit exists; elsewhere every admitted n takes the pool.
            pooled = n < P._TRMV_SME_MIN
            @test pooled || P._SME_F64
            sme0 = P._SME_GEMV_CALLS[]
            @test ran(p, () -> nmv!(A, copy(x0), ul, dg)) == pooled
            @test pooled || T !== Float64 || P._SME_GEMV_CALLS[] > sme0
            P.set_num_threads(1)
            want = (t = copy(x0); nmv!(A, t, ul, dg); t)
            P.set_num_threads(nt)
            @test bitsame((t = copy(x0); nmv!(A, t, ul, dg); t), want)
            # FORCE THE LOSS: the fallback must run the same row body the chunks run.
            lost0 = P._MT_LOST[]
            held = !Threads.atomic_cas!(P._MT_CLAIM, false, true)
            @test held
            local xf
            held && try
                xf = copy(x0); nmv!(A, xf, ul, dg)
            finally
                P._MT_CLAIM[] = false
            end
            @test P._MT_LOST[] == lost0 + pooled   # a call that asks for no pool loses no claim
            @test bitsame(xf, want)
            # Each task owns its operand (`let`), so no variable is shared across the spawned closures.
            tasks = [
                @spawn (
                    let w = copy(x0)
                        nmv!(A, w, ul, dg); w
                    end
                ) for _ in 1:(2 * nt)
            ]
            got = fetch.(tasks)
            @test allunique(objectid.(got))
            for g in got
                @test bitsame(g, want)
            end
            # The C-ABI entry, as LinearAlgebra reaches it after activate().
            xa = copy(x0)
            P.activate()
            ranact = try
                ran(p, () -> BLAS.trmv!(ul, 'N', dg, A, xa))
            finally
                P.deactivate()
            end
            @test ranact == pooled
            @test bitsame(xa, want)
            xw = copy(x0)
            a_nmv(A, x, ul, dg) = @allocated P.trmv!(A, x; uplo = ul, diag = dg)
            for warm in 1:2
                a_nmv(A, xw, ul, dg)
                warm == 1 && sleep(0.05)
            end
            @test minimum(a_nmv(A, xw, ul, dg) for _ in 1:8) == 0
        end
        P.set_num_threads(1)
    end
end

# ── req#11 FOR symv: bitwise reproducibility across thread counts ──────────────────────────────────
#
# symv is the one threaded op whose PARALLEL form had to be pushed back onto the SERIAL path, and that
# is what this item guards. It splits columns, but a column block writes `y` rows OUTSIDE its own
# range (every column of a symmetric matrix scatters across the diagonal), so workers need private
# `y` vectors — "notepads" — folded afterwards in BLOCK order.
#
# A notepad starts at ZERO, so the folded form computes `y0 + (0+c1+c2)` where an unblocked sweep
# computes `((y0+c1)+c2)`. Different bits. A caller that LOSES the pool claim runs serially, so unless
# the serial path is ALSO blocked-and-folded, the same call returns different bits depending on a race
# — the defect `6940a2d3` shipped. Hence `_symv_blocked!` is the only form wherever `_symv_nblk > 1`,
# at every thread count including one, and the lost-claim branch calls it with its own arena notepad.
#
# `_symv_nblk` returns 1 past about 2x L3, because the fold costs 0.2-0.9% and symv's SERIAL gate at
# n=4096 is 0.995 on Zen4 and 1.000 on Zen3 — it cannot afford it. So the sizes below must
# straddle that cut: one inside (grid live, notepads used, pool admitted) and one outside (grid
# collapsed to 1, not a single notepad touched, byte-identical to the unblocked kernel).
@testitem "symv: bit-identical at every thread count, both sides of the nblk cut" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X))
        @testset "$T" for T in (Float64, Float32)
            # `nin` sits inside the residency cut, `nout` beyond it. Derived from the same expression
            # `_symv_nblk` uses, so the pair keeps straddling the cut if that constant ever moves.
            ncut = isqrt((2 * P._L3_BYTES * 2) ÷ sizeof(T))
            nin = max(64, (ncut * 3) ÷ 4)
            nout = ncut * 2
            @test P._symv_nblk(nin, T) > 1        # the grid is live here …
            @test P._symv_nblk(nout, T) == 1      # … and collapsed here
            @testset "uplo=$ul n=$n" for ul in ('U', 'L'), n in (nin, nout)
                A = randn(T, n, n)
                x = randn(T, n)
                y0 = randn(T, n)
                α = T(0.75)                        # NOT a power of two
                @testset "beta=$β" for β in (zero(T), one(T), T(2.5))
                    P.set_num_threads(1)
                    want = (t = copy(y0); P.symv!(t, A, x; uplo = ul, alpha = α, beta = β); t)
                    for nw in (2, nt)
                        P.set_num_threads(nw)
                        @test bitsame((t = copy(y0); P.symv!(t, A, x; uplo = ul, alpha = α, beta = β); t), want)
                    end
                    P.set_num_threads(1)
                end
            end
        end
    end
end

# Liveness, plus the two properties that only hold if the nblk cut works: inside the cut there is a
# grid to split, so the pool is dispatched for every call the SME arm declines; outside it there is
# not, so the pool stays out whatever the route — and that half is what protects the serial gate cells
# at n=4096 that A-restricted exists to keep green.
@testitem "symv: the pool runs inside the nblk cut and not outside it" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @spawn
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        ran(p, f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)
        # BOTH TYPES, because inside the cut `_symv!` reaches `_symv_split!` before the thread seam
        # wherever `Float64 && n >= _SYMV_SME_MIN` holds, and that split owns the matrix unit rather
        # than dividing the call. So the pool runs inside the cut exactly when the SME arm declines,
        # which for Float32 is always — and that is what keeps the grid, the lost-claim fallback and
        # its arena notepad covered on SME hardware. `_SYMV_SME_MIN` is `typemax(Int)` without SME,
        # so off it both types thread inside the cut.
        @testset "$T" for T in (Float64, Float32)
            P.set_num_threads(nt)
            p = P._gemm_pool(T)
            ncut = isqrt((2 * P._L3_BYTES * 2) ÷ sizeof(T))
            nin = (ncut * 3) ÷ 4
            nout = ncut * 2
            α = T(0.75); β = T(2.5)
            Ai = randn(T, nin, nin); xi = randn(T, nin); yi = randn(T, nin)
            @test P._symv_workers(nin, P._symv_nblk(nin, T), T) > 1
            sme = T === Float64 && nin >= P._SYMV_SME_MIN
            @test ran(p, () -> P.symv!(copy(yi), Ai, xi; uplo = 'L', alpha = α, beta = β)) == !sme
            # OUTSIDE the cut `_symv_nblk` is 1, so there is no grid to split and the pool must stay
            # out. If this ever reports true, the fold is being paid at n=4096 and two serial gate
            # cells go red.
            Ao = randn(T, nout, nout); xo = randn(T, nout); yo = randn(T, nout)
            # `beta = 1`: the scaling of `y` is a `scal!`, which has its own threading and uses the pool
            # for a `y` of 128 KiB or more; a part with a large L3 gets there with `nout`.
            @test !ran(p, () -> P.symv!(copy(yo), Ao, xo; uplo = 'L', alpha = α, beta = one(T)))
            # The threaded answer must equal the serial one, and the CONCURRENT case must too — all
            # but one caller loses the claim and runs `_symv_blocked!` with its own arena notepad.
            y1 = copy(yi); P.symv!(y1, Ai, xi; uplo = 'L', alpha = α, beta = β)
            P.set_num_threads(1)
            y2 = copy(yi); P.symv!(y2, Ai, xi; uplo = 'L', alpha = α, beta = β)
            @test y1 == y2
            P.set_num_threads(nt)
            # FORCE THE LOSS rather than hoping for it. This is the branch that runs `_symv_blocked!`
            # on its OWN arena notepad instead of the pool buffer, so it is the one symv path with
            # distinct scratch ownership — and a spawn storm that happens to serialise never enters
            # it. Skipped under SME, which returns before the claim.
            if !sme
                lost0 = P._MT_LOST[]
                held = !Threads.atomic_cas!(P._MT_CLAIM, false, true)
                @test held
                local yf
                held && try
                    yf = copy(yi); P.symv!(yf, Ai, xi; uplo = 'L', alpha = α, beta = β)
                finally
                    P._MT_CLAIM[] = false
                end
                @test P._MT_LOST[] == lost0 + 1
                @test yf == y2
            end
            # Each task owns its operand (`let`), so no variable is shared across the spawned closures.
            tasks = [
                @spawn (
                    let w = copy(yi)
                        P.symv!(w, Ai, xi; uplo = 'L', alpha = α, beta = β); w
                    end
                ) for _ in 1:(nt + 1)
            ]
            got = fetch.(tasks)
            @test allunique(objectid.(got))
            for g in got
                @test g == y2
            end
        end
        P.set_num_threads(1)
    end
end

# ── req#11 FOR gbmv-N: bitwise reproducibility across thread counts ────────────────────────────────
#
# The cheapest threaded op in BLAS-2, and the item records WHY so the next reader does not reach for
# symv's machinery. gbmv-N splits OUTPUT ROW BANDS. A band of a BANDED matrix needs only the columns
# within `kl + ku` of its own rows — not a strided sweep of whole rows, which is what made row bands
# wrong for symv — so the bands are write-disjoint in `y`, every `y[i]` keeps its whole column chain
# on one worker in ascending column order, and there is no partial, no fold and no route token.
#
# Two arms must both be covered, because the kernel picks between them on `kl + ku + 1` against
# `_GBMV_CONV_MAX` (48 on AVX-512, 20 on AVX2): the row-blocked convolution for a narrow band and the
# per-column axpy for a wide one. The benched band of 33 is CONV on AVX-512 and AXPY on AVX2, so a
# test that pinned one width would silently cover only one arm on each box.
#
# Sizes: `n` past the pool's admission floor — with band `b` the traffic is `n*b*sizeof(T)` against
# `_L1_MT_MIN` — and an `m` that is not a multiple of the vector width so the masked tail block runs.
@testitem "gbmv-N: bit-identical at every thread count, both band arms" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        bitsame(X, Y) = length(X) == length(Y) && all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X))
        @testset "$T" for T in (Float64, Float32)
            cmax = P._GBMV_CONV_MAX
            bmax = P._GBMV_MT_BAND_MAX
            # THREE BANDS, because the serial arm and the admission now key on DIFFERENT constants and
            # all three combinations are reachable:
            #   inside the serial cut   — serial arm is conv, and the pool admits
            #   past it, inside bmax    — serial arm is axpy while a WORKER takes conv. The informative
            #                             case: the lost-claim path and the winners run different arms.
            #   past bmax               — the pool declines, so the op is genuinely serial
            @testset "band=$(2k + 1) $why" for (k, why) in (
                    (max(1, (cmax - 1) ÷ 4), "serial-arm=conv, threads"),
                    (cmax, "serial-arm=axpy, threads (loser and workers differ)"),
                    (bmax, "serial-arm=axpy, pool DECLINES"),
                )
                b = 2k + 1
                # Past `_L1_MT_MIN` for this band, and m deliberately off a vector-width multiple.
                n = max(512, cld(2 * P._L1_MT_MIN, b * sizeof(T)))
                m = n + 3
                AB = randn(T, b, n); x = randn(T, n); y0 = randn(T, m)
                α = T(0.75)
                # ADMISSION KEYS ON `_GBMV_MT_BAND_MAX`, NOT ON THE SERIAL ARM. A row-band call takes
                # the convolution arm whatever the band, so the band at which the axpy arm overtakes
                # convolution on ONE core says nothing about whether a split is worth making.
                # `set_num_threads` FIRST — `_gbmvn_workers` early-outs on `_MT_NTHREADS[] > 1` before
                # it looks at the band, so asking while threading is off answers 1 for every shape.
                P.set_num_threads(nt)
                @test (P._gbmvn_workers(m, n, k, k, T) > 1) == (b <= bmax)
                P.set_num_threads(1)
                # THE INVARIANT THE ROUTING NOW RESTS ON, asserted rather than assumed. A row-band call
                # convolves and the unsplit entry takes the serial arm, so a worker and a claim-loser
                # can run DIFFERENT kernels on the same problem. req#11 permits that only while the two
                # agree bit for bit — they do, because both accumulate each `y[i]` over columns in
                # ascending `j`. Compared under `bitstring`, never a tolerance: a 1e-16 divergence here
                # would be a divergence.
                let ya = copy(y0), yc = copy(y0)
                    P._gbmv_n_simd!(m, n, k, k, α, AB, x, ya, 0, m)   # unsplit: the serial arm
                    P._gbmv_conv!(m, n, k, k, α, AB, x, yc, 0, m)     # what every worker runs
                    @test bitsame(ya, yc)
                end
                # An infinite x[j] reaches the rows of column j and no other row, in either kernel.
                let xi = copy(x), ya = copy(y0), yc = copy(y0), j = n ÷ 2
                    xi[j] = T(Inf)
                    P._gbmv_n_simd!(m, n, k, k, α, AB, xi, ya, 0, m)
                    P._gbmv_conv!(m, n, k, k, α, AB, xi, yc, 0, m)
                    @test bitsame(ya, yc)
                    @test findall(!isfinite, yc) == collect((j - k):(j + k))
                end
                @testset "beta=$β" for β in (zero(T), one(T), T(2.5))
                    P.set_num_threads(1)
                    want = (t = copy(y0); P.gbmv!(t, AB, x, m, k, k; alpha = α, beta = β); t)
                    for nw in (2, nt)
                        P.set_num_threads(nw)
                        @test bitsame((t = copy(y0); P.gbmv!(t, AB, x, m, k, k; alpha = α, beta = β); t), want)
                    end
                    P.set_num_threads(1)
                end
            end
        end
    end
end

# The serial kernel of a shape and the convolution kernel, which every worker runs, give the same
# bits: rectangular both ways, orders that leave no column, one column or a few columns clear of the
# matrix edge, odd and even bands, and the narrowest ones.
@testitem "gbmv-N: serial kernel and convolution kernel agree bit for bit over shapes" begin
    using PureBLAS
    @testset "$T" for T in (Float64, Float32)
        for m in (1, 2, 7, 33, 34, 35, 50, 65), n in (1, 3, 17, 33, 36, 51, 67), kl in (0, 1, 2, 8, 16, 17), ku in (0, 1, 5, 16, 19)
            AB = randn(T, kl + ku + 1, n); x = randn(T, n); y0 = randn(T, m); α = T(0.7)
            ys = copy(y0); PureBLAS._gbmv_n_simd!(m, n, kl, ku, α, AB, x, ys, 0, m)
            yc = copy(y0); PureBLAS._gbmv_conv!(m, n, kl, ku, α, AB, x, yc, 0, m)
            @test all(ys .=== yc)
        end
    end
end

# Liveness plus the lost-claim path. gbmv-N has no partial buffer, so the fallback is simply the
# unsplit kernel over `[0, m)` — the assertion here is that this really does equal the banded result,
# which is the property that lets the fallback stay that simple.
@testitem "gbmv-N: the pool runs and losing the claim agrees" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads, @spawn
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        P.set_num_threads(nt)
        p = P._gemm_pool(Float64)
        # THE BAND IS DERIVED FROM THE ARM CUT, AND ASYMMETRIC. Only the convolution arm is admitted
        # to the pool (`_gbmvn_workers` declines anything wider than `_GBMV_CONV_MAX`, which is 48 on
        # AVX-512 and 20 on AVX2), so a fixed band of 33 threaded on one ISA and not the other — it
        # has to come from the cut. `kl != ku` because the half-widths ride in the `A` slot's `n` and
        # `ld`: with a symmetric band a swapped pair reads identically.
        cmax = P._GBMV_CONV_MAX
        ku = max(2, (cmax - 1) ÷ 2); kl = max(1, ku ÷ 2); b = kl + ku + 1
        @test b <= cmax && kl != ku                   # conv arm, and the pair is distinguishable
        n = max(512, cld(2 * P._L1_MT_MIN, b * sizeof(Float64)))
        m = n + 3
        AB = randn(b, n); x = randn(n); y0 = randn(m)
        ran(f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)
        @test P._gbmvn_workers(m, n, kl, ku, Float64) > 1
        @test ran(() -> P.gbmv!(copy(y0), AB, x, m, kl, ku; alpha = 0.75, beta = 2.5))
        y1 = copy(y0); P.gbmv!(y1, AB, x, m, kl, ku; alpha = 0.75, beta = 2.5)
        P.set_num_threads(1)
        y2 = copy(y0); P.gbmv!(y2, AB, x, m, kl, ku; alpha = 0.75, beta = 2.5)
        @test y1 == y2
        # FORCED LOSS FIRST. The gbmv-N fallback is the one that must rebuild the banded store at its
        # OWN height — `C.m` is the output row count, not `kl+ku+1` — so it is exactly the branch a
        # serialised spawn storm would skip. See the ger item.
        P.set_num_threads(nt)
        lost0 = P._MT_LOST[]
        held = !Threads.atomic_cas!(P._MT_CLAIM, false, true)
        @test held
        local yf
        held && try
            yf = copy(y0); P.gbmv!(yf, AB, x, m, kl, ku; alpha = 0.75, beta = 2.5)
        finally
            P._MT_CLAIM[] = false
        end
        @test P._MT_LOST[] == lost0 + 1
        @test yf == y2
        # Each task owns its operand (`let`), so no variable is shared across the spawned closures.
        tasks = [
            @spawn (
                let w = copy(y0)
                    P.gbmv!(w, AB, x, m, kl, ku; alpha = 0.75, beta = 2.5); w
                end
            ) for _ in 1:(2 * nt)
        ]
        got = fetch.(tasks)
        @test allunique(objectid.(got))
        for g in got
            @test g == y2
        end
        # THE WIDE ARM MUST DECLINE THE POOL, and this is the assertion that pins the admission rule
        # rather than the speed that motivated it. Threading the per-column axpy arm measured 0.31x
        # to 0.35x of its own serial path on AVX2 while the convolution arm gains 2.82x to 3.72x on
        # AVX-512 — same code, same shapes, the cut decides. The shape here is also a band TALLER than
        # the output (`kl+ku+1 > m`, asymmetric), which is what separates the banded store's height
        # from `C.m`; it stays as a serial correctness case so that distinction keeps a test.
        mt_, nt_, kl2, ku2 = 300, 64, 0, 399
        @test (kl2 + ku2 + 1) > cmax && (kl2 + ku2 + 1) > mt_
        ABt = randn(kl2 + ku2 + 1, nt_); xt = randn(nt_); yt0 = randn(mt_)
        P.set_num_threads(1)
        yt2 = copy(yt0); P.gbmv!(yt2, ABt, xt, mt_, kl2, ku2; alpha = 0.75, beta = 2.5)
        P.set_num_threads(nt)
        @test P._gbmvn_workers(mt_, nt_, kl2, ku2, Float64) == 1
        @test !ran(() -> P.gbmv!(copy(yt0), ABt, xt, mt_, kl2, ku2; alpha = 0.75, beta = 2.5))
        ytw = copy(yt0); P.gbmv!(ytw, ABt, xt, mt_, kl2, ku2; alpha = 0.75, beta = 2.5)
        @test ytw == yt2
        P.set_num_threads(1)
    end
end

# ── req#10 FOR THE THREADED BLAS-2 ENTRIES ─────────────────────────────────────────────────────────
#
# Every threaded op added here had a bit-identity test and a liveness witness and NO allocation test.
# That is the gap the gemm entry does not have, and it is the gap that caught a real regression there:
# two trailing `Int` defaults on `_gemm_threaded!` put 112 bytes on every single `gemm!` call, found
# only because `test/gemm_tests.jl` measures it. The band half-widths now ride in the `A` slot's `n`
# and `ld` precisely to avoid re-adding those parameters, so this is the test that keeps them out.
#
# A LIVENESS WITNESS PER OP, not just the allocation count. `@allocated` reads 0 for a call that
# declined to thread, so without `ran(...)` this item would certify the serial entries and say nothing
# at all about the threaded ones.
#
# `@allocated` goes through a CONCRETELY TYPED function, never at testitem scope, where the
# measurement reports phantom bytes for boxing the return value. Two warm-up passes with a sleep
# between them: the first covers buffer growth on the first call at a given grid, the second wakes the
# workers from a real park rather than from inside their polling window.
@testitem "L2 real: threaded entries are allocation-free at steady state" tags = [:checks] begin
    using PureBLAS, LinearAlgebra
    using Base.Threads: nthreads
    const P = PureBLAS
    nt = min(6, nthreads())
    if nt < 2
        @test_skip "needs >=2 julia threads"
    else
        P.set_num_threads(nt)
        p = P._gemm_pool(Float64)
        ran(f) = (g0 = @atomic p.gen; f(); (@atomic p.gen) != g0)

        m, n = 2048, 512                       # 8.4 MB of A: past the admission floor on every box
        A = randn(m, n); xn = randn(n); xm = randn(m)
        yn = randn(n); ym = randn(m)
        S = randn(1024, 1024); xs = randn(1024); ys = randn(1024)   # 4.2 MB triangle: inside the grid
        # Band from the ARM CUT, not a literal: only the convolution arm is admitted to the pool, so a
        # fixed 33 threaded on AVX-512 and not on AVX2 and the liveness witness below would fail there.
        kl = ku = max(1, (P._GBMV_CONV_MAX - 1) ÷ 4)
        # SIZED FROM BOTH CONSTANTS THAT GATE THREADING, not just the band. Deriving the band from the
        # arm cut is necessary and not sufficient: `_gbmvn_workers` also asks `_l1_workers`, which
        # declines unless the column working set clears `_L1_MT_MIN`. That floor is MACHINE-SCALED —
        # 128 KB on this fleet's x86, 512 KB on Apple silicon — so an `nb` that clears one box's floor
        # can sit under another's, and then the liveness assertion below fails on the bigger-floor box
        # while passing here. The ×2 is margin, and a larger working set clears a smaller floor too, so
        # deriving it cannot cost coverage on any box.
        mb = 4096
        nb = max(2048, 2 * cld(P._L1_MT_MIN, (kl + ku + 1) * sizeof(Float64)))
        AB = randn(kl + ku + 1, nb); xb = randn(nb); yb = randn(mb)
        nv = max(2 * nt * P._red_block(Float64), cld(P._L1_MT_MIN, sizeof(Float64))) + 3
        v = randn(nv)

        a_ger(al, u, w, M) = @allocated P.ger!(al, u, w, M)
        a_gemvn(y, M, u) = @allocated P.gemv!(y, M, u; alpha = 0.75, beta = 2.5)
        a_gemvt(y, M, u) = @allocated P.gemv!(y, M, u; alpha = 0.75, beta = 2.5, trans = 'T')
        a_symv(y, M, u) = @allocated P.symv!(y, M, u; uplo = 'L', alpha = 0.75, beta = 2.5)
        a_gbmvn(y, M, u) = @allocated P.gbmv!(y, M, u, mb, kl, ku; alpha = 0.75, beta = 2.5)
        a_iamax(u) = @allocated P.iamax(u)

        for warm in 1:2
            P.ger!(0.75, xm, yn, A)
            P.gemv!(ym, A, xn; alpha = 0.75, beta = 2.5)
            P.gemv!(yn, A, xm; alpha = 0.75, beta = 2.5, trans = 'T')
            P.symv!(ys, S, xs; uplo = 'L', alpha = 0.75, beta = 2.5)
            P.gbmv!(yb, AB, xb, mb, kl, ku; alpha = 0.75, beta = 2.5)
            P.iamax(v)
            warm == 1 && sleep(0.05)
        end

        # ASSERT THE ROUTE, NOT THE POOL. Each op below must take the path this item was written for,
        # and on Apple silicon that path is NOT the pool: every SME route is selected at the threaded
        # entry and declines the worker pool, so an unconditional `ran` is false there for the four
        # SME-eligible ops. The failure mode that matters is the one it hides — a bare `ran` fails
        # loudly, but the allocation minima below it would then be measuring whichever path DID run
        # while still reporting green, which is the same vacuous-pass shape the dedicated witnesses
        # above were fixed for.
        #
        # The predicates are the op's own, not a single host test: `_sme_ger_eligible` and the two
        # gemv predicates read the operands, and symv's cut is a size. gbmv has no SME route at all,
        # so it stays unconditional — a `!sme` written there would be a guess rather than a guard.
        sme_ger = P._sme_ger_eligible(Float64, m, n, false, A, xm, yn, 1, 1)
        sme_gemvn = P._sme_gemv_eligible(Float64, m, n, false, false, A, xn, ym, 1, 1, 2.5)
        sme_gemvt = P._sme_gemvt_eligible(Float64, m, n, true, false, A, xm, yn, 1, 1)
        sme_symv = size(S, 1) >= P._SYMV_SME_MIN
        @test ran(() -> P.ger!(0.75, xm, yn, A)) == !sme_ger
        @test ran(() -> P.gemv!(ym, A, xn; alpha = 0.75, beta = 2.5)) == !sme_gemvn
        @test ran(() -> P.gemv!(yn, A, xm; alpha = 0.75, beta = 2.5, trans = 'T')) == !sme_gemvt
        @test ran(() -> P.symv!(ys, S, xs; uplo = 'L', alpha = 0.75, beta = 2.5)) == !sme_symv
        @test ran(() -> P.gbmv!(yb, AB, xb, mb, kl, ku; alpha = 0.75, beta = 2.5))
        @test ran(() -> P.iamax(v))

        # The minima below stand on either route. Allocation-free at steady state is required of a
        # bang entry on EVERY path it can take (req#10), so where SME owns the call these measure the
        # SME path's steady state rather than the pool's — a different question than the item's title
        # suggests, and an equally required answer.

        @test minimum(a_ger(0.75, xm, yn, A) for _ in 1:8) == 0
        @test minimum(a_gemvn(ym, A, xn) for _ in 1:8) == 0
        @test minimum(a_gemvt(yn, A, xm) for _ in 1:8) == 0
        @test minimum(a_symv(ys, S, xs) for _ in 1:8) == 0
        @test minimum(a_gbmvn(yb, AB, xb) for _ in 1:8) == 0
        @test minimum(a_iamax(v) for _ in 1:8) == 0

        P.set_num_threads(1)
    end
end

# The gemv-N route (`_gemvn_rowblock_route`, src/blas2/level2.jl) on shapes whose answer follows from
# the detected constants alone, plus bit-identity between the two routes wherever they could be
# chosen. The routes compute each `y[i]` as the same fma chain over j, so a route change must not move
# a bit; that is what lets the route depend on `lda` and `_HW` without touching req#11.
@testitem "gemv-N: route follows the formula, and both routes agree bitwise" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    W = P._vwidth(Float64); sz = 8
    line = P._CACHELINE; way = P._L1_WAY_BYTES
    cs = P._gemvn_minner() ? 2 * P._GEMVN_NP_WIDE : P._GEMV_NP
    big = 4 * P._L1_BYTES                                 # rows that keep A out of L1 at n > cs
    base0 = UInt(64 * line)                               # a line-aligned base address
    route(m, n, lda = m, base = base0) = P._gemvn_rowblock_route(m, n, lda, base, Float64)
    @test P._FKR_gemvn_rb[] < 0                           # unforced, or this tests the force hook
    # (a) L1-resident A
    @test route(P._L1_BYTES ÷ (sz * 64), 64)
    # (b) one row block spans the column
    @test route(last(P._GEMVN_ROWBLOCK_MRS) * W, 4096)
    @test route(P._GEMVN_ONEBLOCK * W, 4096, P._GEMVN_ONEBLOCK * W + 1, base0 + sz)
    @test last(P._GEMVN_ROWBLOCK_MRS) <= P._GEMVN_ONEBLOCK <= 16        # `_gemv_n_oneblock!` has arms to 16
    # (c) n within the panel route's width, stride not a multiple of the L1 way (`big` is one)
    @test route(big + 1, cs) && !route(big + 1, cs + 1, big + 1)
    @test route(big, cs) == (P._gemvn_rb() ÷ 4 >= cs)
    # (d) line-aligned columns up to the cap, a quarter of it when the stride aliases the L1 way
    lda_al = cld(big, line ÷ sz) * (line ÷ sz) + line ÷ sz       # line-aligned
    (lda_al * sz) % way == 0 && (lda_al += line ÷ sz)             # not a multiple of the L1 way
    # A line-aligned multiple of the L1 way. The detected way need not be a multiple of `sz` or of the
    # line (it is `_L1_BYTES ÷ _L1D_ASSOC`, e.g. 32768 ÷ 12 = 2730), so build the stride from their lcm.
    lda_way = lcm(way, line) ÷ sz * 64
    @test (lda_way * sz) % way == 0 && (lda_way * sz) % line == 0
    rb = P._gemvn_rb()
    @test rb == something(P.load_preference(P, "gemvn_rb"), W == 4 ? 64 : 448)
    @test route(lda_al, cs + 1, lda_al) == (rb > cs)
    @test route(lda_al, max(rb, cs + 1), lda_al) == (rb > cs) && !route(lda_al, max(rb, cs) + 1, lda_al)
    @test !route(lda_al + 1, cs + 1, lda_al + 1)                  # misaligned columns
    @test !route(lda_al, cs + 1, lda_al, base0 + sz)              # aligned stride, misaligned base
    # The base the dispatcher sees is the matrix's own: a view starting at row 2 of a line-aligned
    # matrix has every column misaligned.
    Ab = Matrix{Float64}(undef, lda_al, cs + 1)
    if UInt(pointer(Ab)) % line == 0
        a1 = view(Ab, 1:(lda_al - 1), :); a2 = view(Ab, 2:lda_al, :)
        r(A) = P._gemvn_rowblock_route(size(A, 1), size(A, 2), stride(A, 2), UInt(pointer(A)), Float64)
        @test r(a1) == (rb > cs)
        @test !r(a2)
    end
    @test !any(n -> route(553, n), 64:448)                        # 553·8 bytes is not a line multiple
    @test route(lda_way, max(rb ÷ 4, cs + 1), lda_way) == (rb ÷ 4 > cs)
    @test !route(lda_way, max(rb ÷ 4, cs) + 1, lda_way)

    # Row-block height past the panel width: the latency term rules out MR=2 wherever a taller height
    # fits, including the m whose waste is smallest at MR=2.
    if P._gemvn_mr_latency() >= 4
        @test all(m -> P._gemvn_rowblock_mr(m, 512, W, Float64) != 2, (560, 1032, 1424, 4104))
    end

    # Both routes, forced, over shapes on each side of every clause; padded and misaligned lda.
    bitsame(X, Y) = all(i -> bitstring(X[i]) == bitstring(Y[i]), eachindex(X, Y))
    # (m, n, lda, first row): the last two start the view at row 2, so the base is misaligned.
    shapes = (
        (553, 200, 553, 1), (553, 200, 560, 1), (768, 100, 769, 1), (64, 300, 64, 1),
        (1031, 9, 1040, 1), (300, 40, 300, 1), (2048, 131, 2048, 1), (767, 100, 768, 2),
        (2879, 300, 2880, 2),
        # one block past the tallest row-block height (`_gemv_n_oneblock!`), every vector count of both types
        (65, 40, 65, 1), (73, 9, 80, 2), (81, 33, 81, 1), (89, 20, 89, 1), (100, 100, 100, 1),
        (105, 17, 105, 1), (113, 30, 120, 2), (128, 50, 128, 1), (129, 40, 129, 1), (150, 33, 150, 1),
        (161, 20, 161, 1), (180, 9, 180, 1), (200, 50, 200, 1), (209, 17, 216, 2), (230, 30, 230, 1),
        (256, 40, 256, 1),
    )
    try
        @testset "$T m=$m n=$n lda=$lda r0=$r0" for T in (Float64, Float32), (m, n, lda, r0) in shapes
            A = view(randn(T, lda, n), r0:(r0 + m - 1), :); x = randn(T, n); y0 = randn(T, m)
            for β in (zero(T), T(1.5))
                ys = map((typemax(Int), 0)) do f
                    P._FKR_gemvn_rb[] = f
                    y = copy(y0); P.gemv!(y, A, x; alpha = T(0.75), beta = β); y
                end
                P._FKR_gemvn_rb[] = -1
                @test bitsame(ys[1], ys[2])
                @test ys[1] ≈ T(0.75) * (A * x) + β * y0
            end
        end
    finally
        P._FKR_gemvn_rb[] = -1
    end
end

@testitem "L2 banded and packed: a view of a larger array works with bounds checks on" begin
    using PureBLAS, LinearAlgebra
    P = PureBLAS
    # Segments of an operand are validated only under --check-bounds=yes; the check must know views.
    n = 40; k = 6
    v(x) = (p = zeros(length(x) + 6); p[4:(end - 3)] = x; view(p, 4:(length(x) + 3)))
    w(A) = (p = zeros(size(A, 1) + 5, size(A, 2) + 2); q = view(p, 3:(size(A, 1) + 2), 2:(size(A, 2) + 1)); q .= A; q)
    x = [sin(i) for i in 1:n]; y = [cos(i) for i in 1:n]; AP = [sin(3i) for i in 1:(n * (n + 1) ÷ 2)]; AB = [cos(i + 5j) for i in 1:(k + 1), j in 1:n]
    B = P.SIMDBackend()
    for uplo in ('L', 'U')
        @test P.spmv!(B, v(y), v(AP), v(x); uplo, alpha = 0.75, beta = 0.5) ≈ P.spmv!(B, copy(y), AP, x; uplo, alpha = 0.75, beta = 0.5)
        @test P.sbmv!(B, v(y), w(AB), v(x); uplo, alpha = 0.75, beta = 0.5) ≈ P.sbmv!(B, copy(y), AB, x; uplo, alpha = 0.75, beta = 0.5)
    end
    # The check itself: inside passes, one element past either end of the view throws.
    a = view(collect(1.0:20.0), 5:14)
    @test isnothing(P._seg_check(a, 0, 10)) && isnothing(P._seg_check(a, 9, 1)) && isnothing(P._seg_check(a, 50, 0))
    @test_throws BoundsError P._seg_check(a, 1, 10)
    @test_throws BoundsError P._seg_check(a, -1, 2)
    m = view(zeros(10, 10), 2:5, 3:6)                              # columns 10 apart, 4 rows: 34 elements
    @test isnothing(P._seg_check(m, 30, 4))
    @test_throws BoundsError P._seg_check(m, 31, 4)
end

@testitem "sbmv and spmv match the dense symmetric product at every band and order" begin
    using LinearAlgebra
    P = PureBLAS
    steady(f::F, args::Vararg{Any, N}) where {F, N} = (f(args...); @allocated f(args...))
    band!(y, AB, x, uplo) = PureBLAS.sbmv!(y, AB, x; uplo, alpha = 0.75, beta = -0.5)
    for n in (1, 2, 3, 5, 8, 17, 18, 33, 40, 64, 101), k in (0, 1, 2, 3, 4, 7, 16, 17, 31, 46, 47), uplo in ('U', 'L'), pad in (0, 3)
        k < n || k == 0 || continue
        M = [abs(i - j) <= k ? sin(i * j + 0.3 * (i + j)) : 0.0 for i in 1:n, j in 1:n]
        buf = fill(NaN, k + 1 + pad, n); AB = pad == 0 ? buf : view(buf, 1:(k + 1), :)
        for j in 1:n, i in max(1, j - k):min(n, j + k)
            (uplo == 'U' ? i <= j : i >= j) || continue
            AB[uplo == 'U' ? k + 1 + i - j : 1 + i - j, j] = M[i, j]
        end
        x = [cos(2i) for i in 1:n]; y0 = [sin(5i) for i in 1:n]; y = copy(y0)
        P.sbmv!(y, AB, x; uplo, alpha = 0.75, beta = -0.5)
        @test y ≈ 0.75 * (M * x) - 0.5 * y0
        @test steady(band!, y, AB, x, uplo) == 0
        AB32 = Float32.(replace(AB, NaN => 0)); y32 = Float32.(y0)
        PureBLAS.sbmv!(y32, AB32, Float32.(x); uplo, alpha = 0.75f0, beta = -0.5f0)
        @test y32 ≈ Float32.(0.75 * (M * x) - 0.5 * y0) rtol = 1.0f-4
    end
    for n in (1, 2, 3, 4, 5, 9, 16, 17, 31, 64, 100), uplo in ('U', 'L')
        M = [sin(i * j + 0.3 * (i + j)) for i in 1:n, j in 1:n]
        AP = uplo == 'U' ? [M[i, j] for j in 1:n for i in 1:j] : [M[i, j] for j in 1:n for i in j:n]
        x = [cos(2i) for i in 1:n]; y0 = [sin(5i) for i in 1:n]; y = copy(y0)
        P.spmv!(y, AP, x; uplo, alpha = 0.75, beta = -0.5)
        @test y ≈ 0.75 * (M * x) - 0.5 * y0
    end
end

@testitem "symv reads only its triangle at every order" begin
    dense!(y, A, x, uplo) = PureBLAS.symv!(y, A, x; uplo, alpha = 0.75, beta = -0.5)
    # From four lanes on a panel is as wide as one vector, capped at `_SYMV_NB`.
    for T in (Float64, Float32)
        W = PureBLAS._vwidth(T)
        @test PureBLAS._symv_nb(T) == (W >= 4 ? min(PureBLAS._SYMV_NB, W) : PureBLAS._SYMV_NB)
    end
    steady(f::F, args::Vararg{Any, N}) where {F, N} = (f(args...); @allocated f(args...))
    for T in (Float64, Float32), n in vcat(1:40, 63:65, 127:129), uplo in ('U', 'L')
        M = T[sin(i * j + 0.3 * (i + j)) for i in 1:n, j in 1:n]
        A = T[(uplo == 'U' ? i <= j : i >= j) ? M[i, j] : NaN for i in 1:n, j in 1:n]
        x = T[cos(2i) for i in 1:n]; y0 = T[sin(5i) for i in 1:n]; y = copy(y0)
        dense!(y, A, x, uplo)
        @test y ≈ T(0.75) * (M * x) - T(0.5) * y0
        @test steady(dense!, y, A, x, uplo) == 0
    end
end
