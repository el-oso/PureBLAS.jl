@testitem "Native API: conj/unconj dot semantics" begin
    using PureBLAS
    x = randn(ComplexF64, 64); y = randn(ComplexF64, 64)
    @test PureBLAS.dot(x, y) ≈ sum(conj.(x) .* y)   # conjugated (LinearAlgebra.dot convention)
    @test PureBLAS.dotu(x, y) ≈ sum(x .* y)         # unconjugated
end

@testitem "Native API: generic scalar path on strided views" begin
    using PureBLAS
    # A strided SubArray is not a DenseArray, so it takes the generic (non-SIMD) loop.
    base = randn(Float64, 200)
    x = @view base[1:2:end]        # 100 elements, stride 2 — not dense
    y = randn(Float64, length(x))
    yref = y .+ 3.0 .* collect(x)
    PureBLAS.axpy!(y, 3.0, x)
    @test y ≈ yref
    @test PureBLAS.nrm2(x) ≈ sqrt(sum(abs2, collect(x)))
end

@testitem "AD: ForwardDiff differentiates the native kernels (Mode 2 value prop)" begin
    using PureBLAS, ForwardDiff, LinearAlgebra
    x = randn(Float64, 128); v = randn(Float64, 128); w = randn(Float64, 128)
    # nrm2 along a direction: d/dt ||x + t v|| = <x+tv, v> / ||x+tv||
    f(t) = PureBLAS.nrm2(x .+ t .* v)
    @test ForwardDiff.derivative(f, 0.0) ≈ dot(x, v) / norm(x)
    # dot is bilinear: d/da dot(a*x, w) = dot(x, w)
    g(a) = PureBLAS.dot(a .* x, w)
    @test ForwardDiff.derivative(g, 1.0) ≈ dot(x, w)
    # gradient of asum (Σ|xᵢ|) is sign.(x)
    @test ForwardDiff.gradient(PureBLAS.asum, x) ≈ sign.(x)
end

@testitem "Native API: dimension mismatch is caught" begin
    using PureBLAS
    @test_throws DimensionMismatch PureBLAS.axpy!(zeros(3), 1.0, zeros(4))
    @test_throws DimensionMismatch PureBLAS.dot(zeros(3), zeros(4))
end

@testitem "Native API: a call with unknown argument types is not inferred" begin
    using PureBLAS
    # `_gate` hides its callee from inference until the argument types are concrete.
    gate_any(a) = PureBLAS._gate(sin, a[1])
    gate_known(x) = PureBLAS._gate(sin, x)
    @test Base.return_types(gate_any, (Vector{Any},)) == [Any]
    @test Base.return_types(gate_known, (Float64,)) == [Float64]
    # So a caller that does not know its matrix type costs no inference of the kernels behind an entry ...
    lu_any(a) = PureBLAS.getrf!(a[1])
    solve_any(a) = PureBLAS.trsm!(a[1], a[2]; alpha = a[3])
    mul_any(a) = PureBLAS.gemm!(a[1], a[2], a[3])
    for f in (lu_any, solve_any, mul_any)
        @test Base.return_types(f, (Vector{Any},)) == [Any]
    end
    # ... and still gets the right answer, through a dynamic call.
    A = [4.0 1.0; 2.0 3.0]
    @test mul_any(Any[zeros(2, 2), A, A]) == A * A
    F, ipiv, info = lu_any(Any[copy(A)])
    @test info == 0 && ipiv == [1, 2] && F ≈ [4.0 1.0; 0.5 2.5]
    # A caller with concrete types sees the entry as before.
    M = Matrix{Float64}
    @test Base.return_types(PureBLAS.getrf!, (M,)) == [Tuple{M, Vector{Int}, Int}]
    @test Base.return_types(PureBLAS.gemm!, (M, M, M)) == [M]
    @test Base.return_types(PureBLAS.dot, (Vector{Float64}, Vector{Float64})) == [Float64]
end

@testitem "Native API: dense BLAS-float arrays reach the entry in pointer form" begin
    using PureBLAS, LinearAlgebra
    const P = PureBLAS
    seen = Any[]
    probe!(B::AbstractMatrix, A::AbstractVecOrMat; scale::Number = true) =
        (push!(seen, (typeof(B), typeof(A))); isempty(B) || (B[1, 1] = scale * A[1]); B)
    lu_like!(A::AbstractMatrix, p::AbstractVector{<:Integer}) = (push!(seen, (typeof(A), typeof(p))); p .= 7; (A, p, 0))
    call(B, A; kw...) = P._pcall(Core.kwcall, (; kw...), probe!, B, A)
    PM = P.PtrMatrix{Float64}; M = Matrix{Float64}
    A = [1.0 2.0; 3.0 4.0]; B = zeros(2, 2)
    # Converted: the entry sees pointers, the caller gets its own array, and the type is inferred.
    @test call(B, A; scale = 2.0) === B && B[1, 1] == 2.0 && seen[end] == (PM, PM)
    @test Base.return_types((B, A) -> P._pcall(probe!, B, A), (M, M)) == [M]
    b = [5.0, 6.0]
    @test P._pcall(probe!, B, b) === B && B[1, 1] == 5.0 && seen[end] == (PM, P.PtrVector{Float64})
    p = zeros(Int, 2); r = P._pcall(lu_like!, A, p)
    @test r[1] === A && r[2] === p && r[3] == 0 && p == [7, 7] && seen[end] == (PM, P.PtrVector{Int})
    @test Base.return_types((A, p) -> P._pcall(lu_like!, A, p), (M, Vector{Int})) == [Tuple{M, Vector{Int}, Int}]
    GC.@preserve A begin   # an argument already in pointer form comes back as it is
        Ap = P._pm(A); r = P._pcall(lu_like!, Ap, p)
        @test r[1] === Ap && r[2] === p && seen[end] == (PM, P.PtrVector{Int})
    end
    buf = zeros(5, 4); V = view(buf, 2:3, 2:3); W = view(copy(A), 1:2, 1:2)
    @test call(V, W) === V && buf[2, 2] == 1.0 && seen[end] == (PM, PM)
    E1 = zeros(0, 0); E2 = zeros(0, 0)   # two empty arrays share an address; each is still returned as itself
    @test call(E1, E2) === E1 && call(E2, E1) === E2 && seen[end] == (PM, PM)
    # Left as it is: a view with a row step, two array types of one pointer type, other element types, lazy wrappers.
    R = view(zeros(4, 2), 1:2:3, :)
    @test call(R, view(A, 1:2, :)) === R && seen[end][1] == typeof(R)
    @test call(V, A) === V && seen[end] == (typeof(V), M)
    @test Base.return_types((B, A) -> P._pcall(probe!, B, A), (typeof(V), M)) == [typeof(V)]
    Bb = zeros(BigFloat, 2, 2)
    @test call(Bb, big.(A)) === Bb && seen[end] == (Matrix{BigFloat}, Matrix{BigFloat})
    @test call(B, Float32.(A)) === B && seen[end] == (M, Matrix{Float32})
    @test call(B, A') === B && seen[end][2] <: Adjoint
    # The entries of the triangular and rank-k group take this route, with unchanged results.
    T = [2.0 1.0; 0.0 4.0]; X = [2.0 4.0; 8.0 4.0]
    @test P.trsm!(copy(X), T) == T \ X && P.trmm!(copy(X), T) == T * X
    C = zeros(2, 2); @test P.syrk!(C, A) === C && UpperTriangular(C) == UpperTriangular(A * A')
    @test Base.return_types(P.trsm!, (M, M)) == [M]
    @test only(Base.return_types(P._gated_trsm!, (PM, PM))) == PM
end
