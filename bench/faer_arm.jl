# The `faer` comparison arm of bench/plots.jl: Julia bindings to the C wrappers in bench/faer, a
# correctness check of every wrapper, and the table that says which plots.jl rows faer is timed on.
# Included by plots.jl only when `faer` is in `arms=`. docs/src/performance_faer.md describes what is
# compared and what differs.
#
# This file times nothing. plots.jl's `sweep_heavy` times each closure below in the same Chairmarks
# windows, on the same restored operands, as the PureBLAS and reference closures of that row.
using Libdl

const _FAER_LIB = joinpath(
    @__DIR__, "faer", "target", "release",
    (Sys.iswindows() ? "" : "lib") * "pbfaer." * Libdl.dlext
)
isfile(_FAER_LIB) || error(
    """
    the faer arm needs $_FAER_LIB, which is not built. Build it with
      (cd bench/faer && cargo build --release --locked)
    """
)

# The toolchain field of every faer arm record: faer version, rustc version, and the vector width
# (bits) that faer's runtime dispatch selects on this machine in this build.
const _FAER_STAMP = unsafe_string(ccall((:pbfaer_build_info, _FAER_LIB), Cstring, ())) *
    "/simd" * string(ccall((:pbfaer_simd_bits, _FAER_LIB), Cint, ()))

_faer_ok(status) = iszero(status) || error("faer reported an error (status $status)")

# Bindings. Every matrix is square with leading dimension n, which is what `Matrix` rows of plots.jl
# hand over. Results that LAPACK returns in separate arrays (pivots, values, vectors, Householder
# factors) stay in buffers inside the library, allocated on the first call at a size and reused;
# `_faer_out` and `_faer_perm` copy them out for the check below.
for (p, T, ev) in (("d", Float64, "syev"), ("z", ComplexF64, "heev"))
    f(s) = QuoteNode(Symbol("pbfaer_", p, s))
    @eval begin
        _faer_gemm!(C::Matrix{$T}, A::Matrix{$T}, B::Matrix{$T}) =
            ccall(($(f("gemm")), _FAER_LIB), Cvoid, (Ptr{$T}, Ptr{$T}, Ptr{$T}, Csize_t), C, A, B, size(A, 1))
        _faer_trsm!(A::Matrix{$T}, B::Matrix{$T}) =
            ccall(($(f("trsm")), _FAER_LIB), Cvoid, (Ptr{$T}, Ptr{$T}, Csize_t), A, B, size(A, 1))
        _faer_potrf!(A::Matrix{$T}) =
            _faer_ok(ccall(($(f("potrf")), _FAER_LIB), Int64, (Ptr{$T}, Csize_t), A, size(A, 1)))
        _faer_getrf!(A::Matrix{$T}) =
            _faer_ok(ccall(($(f("getrf")), _FAER_LIB), Int64, (Ptr{$T}, Csize_t), A, size(A, 1)))
        _faer_geqrf!(A::Matrix{$T}) =
            _faer_ok(ccall(($(f("geqrf")), _FAER_LIB), Int64, (Ptr{$T}, Csize_t), A, size(A, 1)))
        _faer_gesvd(A::Matrix{$T}, vectors::Bool) =
            _faer_ok(ccall(($(f("gesvd")), _FAER_LIB), Int64, (Ptr{$T}, Csize_t, Cint), A, size(A, 1), vectors))
        _faer_syev(A::Matrix{$T}, vectors::Bool) =
            _faer_ok(ccall(($(f(ev)), _FAER_LIB), Int64, (Ptr{$T}, Csize_t, Cint), A, size(A, 1), vectors))
        function _faer_out(::Type{$T}, which::Integer, len::Integer)
            v = Vector{$T}(undef, len)
            _faer_ok(ccall(($(f("out")), _FAER_LIB), Int64, (Cint, Ptr{$T}, Csize_t), which, v, len))
            return v
        end
        function _faer_perm(::Type{$T}, n::Integer)
            v = Vector{Int64}(undef, n)
            _faer_ok(ccall(($(f("perm")), _FAER_LIB), Int64, (Ptr{Int64}, Csize_t), v, n))
            return v .+ 1
        end
    end
end
_faer_geev(A::Matrix{Float64}) =
    _faer_ok(ccall((:pbfaer_dgeev, _FAER_LIB), Int64, (Ptr{Float64}, Csize_t), A, size(A, 1)))

# ── Correctness, before anything is timed ───────────────────────────────────────────────────────────
# Each wrapper is called the way the timed closures call it and its result is checked by a residual
# or against LinearAlgebra. A binding with a wrong argument order or type fails here.
function _faer_selfcheck(::Type{T}, n::Int) where {T}
    tol = 1.0e-10
    rel(x, y) = norm(x - y) / norm(y)
    chk(what, r) = r < tol || error("faer wrapper check failed: $what, $T, n=$n: relative error $r")
    A = randn(T, n, n); B = randn(T, n, n)

    C = zeros(T, n, n); _faer_gemm!(C, A, B)
    chk("gemm", rel(C, A * B))

    Tr = randn(T, n, n) ./ (2n)
    for i in 1:n
        Tr[i, i] = 1 + abs(Tr[i, i])
    end
    X = copy(B); _faer_trsm!(Tr, X)
    chk("trsm", rel(UpperTriangular(Tr) * X, B))

    H = A * A' + n * I
    F = copy(H); _faer_potrf!(F)
    chk("potrf", rel(LowerTriangular(F) * LowerTriangular(F)', H))

    F = copy(A); _faer_getrf!(F)
    chk("getrf", rel(UnitLowerTriangular(F) * UpperTriangular(F), A[_faer_perm(T, n), :]))

    F = copy(A); _faer_geqrf!(F)
    chk("geqrf", rel(UpperTriangular(F)' * UpperTriangular(F), A' * A))

    F = copy(A); _faer_gesvd(F, true)
    s = real(_faer_out(T, 0, n))
    U = reshape(_faer_out(T, 2, n * n), n, n); V = reshape(_faer_out(T, 3, n * n), n, n)
    chk("gesvd vectors", rel(U * Diagonal(s) * V', A))
    chk("gesvd left the input alone", F == A ? 0.0 : 1.0)
    _faer_gesvd(F, false)
    chk("gesvd values", rel(real(_faer_out(T, 0, n)), svdvals(A)))

    S = A + A'
    _faer_syev(S, true)
    w = real(_faer_out(T, 0, n)); Q = reshape(_faer_out(T, 2, n * n), n, n)
    chk("syev vectors", rel(S * Q, Q * Diagonal(w)))
    chk("syev orthogonality", norm(Q' * Q - I) / sqrt(n))
    _faer_syev(S, false)
    chk("syev values", rel(real(_faer_out(T, 0, n)), eigvals(Hermitian(S))))

    if T === Float64
        _faer_geev(A)
        ev = complex.(_faer_out(T, 0, n), _faer_out(T, 1, n))
        # Every eigenvalue makes A - λI singular.
        nA = opnorm(A, 1)
        chk("geev values", maximum(λ -> minimum(svdvals(A - λ * I)), ev) / nA)
        chk("geev trace", abs(sum(ev) - tr(A)) / nA)
    end
    return nothing
end
for T in (Float64, ComplexF64), n in (7, 150)
    _faer_selfcheck(T, n)
end
println(stderr, "▶ faer arm ON ($_FAER_STAMP), one thread — every wrapper passed its correctness check")

# ── Which rows faer is timed on ─────────────────────────────────────────────────────────────────────
# Keyed by plots.jl's (level, row name). `c` is that row's operand tuple, so each closure must follow
# the row's `mk`. A row is listed only when faer computes the same thing; docs/src/performance_faer.md
# lists, per row, what still differs and which rows are left out and why.
_FAER_OPS[("L3", "gemm")] = c -> (_faer_gemm!(c[3], c[1], c[2]); c[3][1])
_FAER_OPS[("L3", "trsm")] = c -> (_faer_trsm!(c[1], c[2]); c[2][1])
_FAER_OPS[("LP", "potrf")] = c -> (_faer_potrf!(c); c[1, 1])
_FAER_OPS[("LP", "getrf")] = c -> (_faer_getrf!(c); c[1, 1])
_FAER_OPS[("LP", "geqrf")] = c -> (_faer_geqrf!(c); c[1, 1])
_FAER_OPS[("LP", "gesvd")] = c -> (_faer_gesvd(c, true); c[1, 1])
_FAER_OPS[("LP", "gesvdN")] = c -> (_faer_gesvd(c, false); c[1, 1])
_FAER_OPS[("LP", "syev")] = c -> (_faer_syev(c, true); c[1, 1])
_FAER_OPS[("LP", "syevN")] = c -> (_faer_syev(c, false); c[1, 1])
_FAER_OPS[("LP", "geev")] = c -> (_faer_geev(c); c[1, 1])
_FAER_OPS[("CL3", "zgemm")] = c -> (_faer_gemm!(c[3], c[1], c[2]); real(c[3][1]))
_FAER_OPS[("CL3", "ztrsm")] = c -> (_faer_trsm!(c[1], c[2]); real(c[2][1]))
_FAER_OPS[("CLP", "zpotrf")] = c -> (_faer_potrf!(c); real(c[1, 1]))
_FAER_OPS[("CLP", "zgetrf")] = c -> (_faer_getrf!(c); real(c[1, 1]))
_FAER_OPS[("CLP", "zgeqrf")] = c -> (_faer_geqrf!(c); real(c[1, 1]))
_FAER_OPS[("CLP", "zgesvd")] = c -> (_faer_gesvd(c, false); real(c[1, 1]))
_FAER_OPS[("CLP", "zheev")] = c -> (_faer_syev(c, true); real(c[1, 1]))
_FAER_OPS[("CLP", "zheevN")] = c -> (_faer_syev(c, false); real(c[1, 1]))
