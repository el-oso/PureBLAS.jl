# The allocation table: one measured call for every public `!` function, for every element type, operand
# layout and option it accepts, and for every C entry that `activate()` registers.
#
# `noalloc_tests.jl` runs it as a test. Run as a script it prints every entry that is not 0 bytes and
# exits with status 1 if there is one:
#
#     julia --startup-file=no -e 'using Pkg; Pkg.activate(temp = true); Pkg.develop(path = ".");
#         Pkg.add("ForwardDiff"); include("test/noalloc_table.jl"); exit(NoallocTable.main())'
#
# That is a user's configuration: a new environment holds none of the package's preferences, so the
# StrictMode checks are off and every tuner measures for itself.
#
# How a call is measured: `StrictMode.allocated_bytes` makes one call, then two more whose larger count
# is kept, so the figure is that of the second and third call (of the second only in `large!`). The inputs are copied back before each
# call, inside the measured window; a copy between two arrays allocates nothing, and one that did would
# fail the case rather than hide something.
#
# What is not covered: element types other than the four BLAS types and dual numbers with one or three
# partials; keyword values the compiler can fold (they are passed as run-time values); operands of
# different layouts in one call; views and strided operands at sizes other than `VIEW_N` or of types
# other than Float64 and ComplexF64 (strided ones: Float64); dual numbers and the C entries above 150 and 300 rows; thread counts
# other than 1 and 4; and calls that throw.
module NoallocTable

# What runs inside a measured window, compiled as usual: the options are stated because a submodule
# takes those of the module around it.
module Measured
    Base.Experimental.@compiler_options optimize = 2 infer = true
    # Copies the inputs back, then makes the call.
    @inline _restore!(a, s) = nothing
    @inline _restore!(a::AbstractArray, s::AbstractArray) = (copyto!(a, s); nothing)
    @inline _restore_all!(::Tuple{}, ::Tuple{}) = nothing
    @inline _restore_all!(a::Tuple, s::Tuple) = (_restore!(a[1], s[1]); _restore_all!(Base.tail(a), Base.tail(s)))
    step!(f::F, args::A, kw::K, saved::S) where {F, A <: Tuple, K <: NamedTuple, S <: Tuple} =
        (_restore_all!(args, saved); f(args...; kw...))
    # Two calls with different shapes in turn; see `alternating!`.
    alternate!(f::F, a::A, sa::S, b::B2, sb::S2, kw::K) where {F, A, S, B2, S2, K} =
        (step!(f, a, kw, sa); step!(f, b, kw, sb); nothing)
end

# Everything else only builds operands and dispatches once per call. Inferring it would compile the whole
# library for every element type inside a few very large functions, at several GB of memory.
Base.Experimental.@compiler_options optimize = 0 infer = false

using PureBLAS, LinearAlgebra, Random, Test
using ForwardDiff: Dual
const P = PureBLAS
const SM = PureBLAS.StrictMode
const B = LinearAlgebra.BLAS
const L = LinearAlgebra.LAPACK
using .Measured: step!, alternate!

struct Row
    what::String
    bytes::Int        # -1: the call threw
    noise::Int
    pool::Bool        # the worker pool ran during the call
    note::String
end

const D1 = Dual{Nothing, Float64, 1}
const D3 = Dual{Nothing, Float64, 3}
const BLAS_TYPES = (Float64, ComplexF64, Float32, ComplexF32)
tname(T) = T <: Dual ? "Dual$(T.parameters[3])" : string(T)

const ROWS = Row[]
const HIT = Set{String}()          # methods that a measured call dispatched to
const REJECTED = Set{Tuple{String, String}}()    # (function, element type) without a method
const LAYOUT = Ref(:dense)
const WHERE = Ref("")
const VIEW_N = 40
const DRY = Ref(false)            # only record which methods the cases dispatch to
const WINDOWS = Ref(2)            # measured calls after the first one

# ── Operands ────────────────────────────────────────────────────────────────────────────────────────
rnd(::Type{T}, d...) where {T} = randn(T, d...)
rnd(::Type{Dual{Nothing, Float64, N}}, d...) where {N} = map(a -> Dual{Nothing}(a, ntuple(_ -> randn(), N)), randn(d...))
iscx(T) = T <: Complex
function spd(T, n)
    M = rnd(T, n, n)
    A = M * M' ./ T(n)
    for i in 1:n
        A[i, i] = real(A[i, i]) + 1
    end
    return A
end
herm(T, n) = (M = rnd(T, n, n); M + M')
symm(T, n) = (M = rnd(T, n, n); M + transpose(M))
# Well conditioned, with random values in the triangle that is not referenced.
tri(T, n) = (A = rnd(T, n, n) ./ T(n); foreach(i -> A[i, i] = T(2), 1:n); A)
gen(T, m, n) = (A = rnd(T, m, n); foreach(i -> A[i, i] += T(4), 1:min(m, n)); A)
pack(A, uplo) = (n = size(A, 1); [A[i, j] for j in 1:n for i in (uplo == 'U' ? (1:j) : (j:n))])
function bandsym(A, k, uplo)
    n = size(A, 1)
    AB = zeros(eltype(A), k + 1, n)
    for j in 1:n, i in (uplo == 'U' ? (max(1, j - k):j) : (j:min(n, j + k)))
        AB[uplo == 'U' ? k + 1 + i - j : 1 + i - j, j] = A[i, j]
    end
    return AB
end

# The operand as this layout stores it: a `Matrix`/`Vector`, a contiguous view whose leading dimension is
# larger than its row count, or a view that takes every second row.
lay(x) = x
function lay(x::AbstractArray)
    LAYOUT[] === :dense && return Array(x)
    m = size(x, 1); r = size(x)[2:end]
    p = LAYOUT[] === :view ? similar(Array(x), m + 3, r...) : similar(Array(x), 2m + 1, r...)
    fill!(p, zero(eltype(x)))
    v = view(p, LAYOUT[] === :view ? (2:(m + 1)) : (2:2:(2m)), map(k -> 1:k, r)...)
    copyto!(v, x)
    return v
end

# Runs a call that only prepares operands. The dry run needs their types alone.
prep(f, args...; kw...) = (DRY[] || f(args...; kw...); nothing)

# ── The measured call ───────────────────────────────────────────────────────────────────────────────
# A pool increments its job counter for every job it runs, so this changes exactly when a call used one.
jobs() = sum((isempty(v) ? 0 : Int(@atomic v[1].gen)) for v in map(P._gemm_poolvec, (Float64, Float32, ComplexF64, ComplexF32)))

function measure!(what, f, args::Tuple, kw::NamedTuple)
    DRY[] && return
    j0 = jobs()
    try
        r = SM.allocated_bytes(step!, (f, args, kw, map(copyarg, args)); warmups = 1, windows = WINDOWS[])
        push!(ROWS, Row(what, r.bytes, r.noise, jobs() != j0, ""))
    catch e
        push!(ROWS, Row(what, -1, 0, false, first(sprint(showerror, e), 200)))
    end
    return
end

copyarg(x) = x
copyarg(x::AbstractArray) = Array(x)
fname(f) = string(nameof(f))
eltof(args) = (i = findfirst(a -> a isa AbstractArray && !(eltype(a) <: Integer), args); eltype(args[i]))

function case!(f, args0...; kw...)
    args = map(lay, args0)
    T = eltof(args)
    tt = Tuple{map(Core.Typeof, args)...}
    if !hasmethod(f, tt)
        push!(REJECTED, (fname(f), tname(T)))
        return
    end
    push!(HIT, string(which(f, tt)))
    opts = join((a for a in args if a isa AbstractChar), "") * join((" $k=$v" for (k, v) in pairs(kw)), "")
    dims = join((join(size(a), "x") for a in args if a isa AbstractArray), ",")
    what = "$(WHERE[]) $(fname(f)) $(tname(T)) $(LAYOUT[]) [$dims] $opts"
    measure!(what, f, args, NamedTuple(kw))
    # The methods that take the backend as their first argument forward to the same code.
    bt = Tuple{P.SIMDBackend, map(Core.Typeof, args)...}
    if LAYOUT[] === :dense && hasmethod(f, bt) && !(string(which(f, bt)) in HIT)
        push!(HIT, string(which(f, bt)))
        measure!("$what (backend)", f, (P.DEFAULT_BACKEND, args...), NamedTuple(kw))
    end
    return
end

# Two shapes in turn. A pool that replaces its buffer by the size of the latest call, instead of growing
# to the largest extent in each dimension, passes every single-shape case and allocates on each call here.
function alternating!(T, p, q)
    tall = gen(T, p, q); wide = gen(T, q, p); k = q; R = real(T); X = rnd(T, p, 3)
    alt(f, a, b; kw...) = (
        a = map(lay, a); b = map(lay, b);
        measure!("$(WHERE[]) $(fname(f)) $(tname(T)) $(p)x$q and $(q)x$p in turn", alternate!, (f, a, map(copyarg, a), b, map(copyarg, b), NamedTuple(kw)), (;))
    )
    alt(P.gemm!, (rnd(T, p, 3), tall, rnd(T, q, 3)), (rnd(T, q, 3), wide, rnd(T, p, 3)))
    alt(P.getrf!, (tall, ints(k)), (wide, ints(k)))
    alt(P.geqrf!, (tall, zeros(T, k)), (wide, zeros(T, k)))
    alt(P.gelqf!, (tall, zeros(T, k)), (wide, zeros(T, k)))
    alt(P.gesvd_vals!, (tall, zeros(R, k)), (wide, zeros(R, k)))
    T <: B.BlasFloat || return
    alt(P.geqp3!, (tall, ints(q), zeros(T, k)), (wide, ints(p), zeros(T, k)))
    alt(P.gels!, ('N', tall, X), ('N', wide, X))
    alt(P.gelsy!, (tall, X, ints(q), 1.0e-6), (wide, X, ints(p), 1.0e-6))
    alt(P.gelsd!, (tall, X, 1.0e-6, zeros(R, k)), (wide, X, 1.0e-6, zeros(R, k)))
    T === Float32 && return
    alt(P.gesvd!, (tall, zeros(T, p, k), zeros(R, k), zeros(T, k, q)), (wide, zeros(T, q, k), zeros(R, k), zeros(T, k, p)))
    return
end

# ── BLAS 1 and 2 ────────────────────────────────────────────────────────────────────────────────────
al(T) = iscx(T) ? T(0.75 + 0.25im) : T(0.75)
be(T) = iscx(T) ? T(0.5 - 0.25im) : T(0.5)

function blas1!(T, n)
    x = rnd(T, n); y = rnd(T, n)
    case!(P.axpy!, y, al(T), x)
    case!(P.scal!, al(T), x)
    iscx(T) && case!(P.scal!, real(al(T)), x)
    case!(P.blascopy!, y, x)
    case!(P.swap!, x, y)
    return
end

function blas2!(T, m, n)
    a = al(T); b = be(T)
    A = rnd(T, m, n); xm = rnd(T, m); xn = rnd(T, n)
    for t in "NTC", bb in (b, zero(T))
        case!(P.gemv!, t == 'N' ? xm : xn, A, t == 'N' ? xn : xm; alpha = a, beta = bb, trans = t)
    end
    case!(P.gemv!, xm, A, xn)
    case!(P.ger!, a, xm, xn, A)
    case!(P.ger!, a, xm, xn, A; conj = true)
    return
end

function blas2sq!(T, n; kb = min(n - 1, 6))
    a = al(T); b = be(T)
    x = rnd(T, n); y = rnd(T, n)
    A = rnd(T, n, n); Tr = tri(T, n)
    AB = rnd(T, kb + 1, n)
    for u in "UL"
        case!(P.symv!, y, A, x; uplo = u, alpha = a, beta = b)
        case!(P.hemv!, y, A, x; uplo = u, alpha = a, beta = b)
        AP = pack(A, u); TP = pack(Tr, u); TB = bandsym(Tr, kb, u)
        case!(P.spmv!, y, AP, x; uplo = u, alpha = a, beta = b)
        case!(P.hpmv!, y, AP, x; uplo = u, alpha = a, beta = b)
        case!(P.spr!, a, x, AP; uplo = u)
        case!(P.spr2!, a, x, y, AP; uplo = u)
        case!(P.hpr!, 0.75, x, AP; uplo = u)
        case!(P.hpr2!, a, x, y, AP; uplo = u)
        case!(P.sbmv!, y, AB, x; uplo = u, alpha = a, beta = b)
        case!(P.hbmv!, y, AB, x; uplo = u, alpha = a, beta = b)
        for t in "NTC", d in "NU"
            case!(P.trmv!, Tr, x; uplo = u, trans = t, diag = d)
            case!(P.trsv!, Tr, x; uplo = u, trans = t, diag = d)
            case!(P.tpmv!, TP, x; uplo = u, trans = t, diag = d)
            case!(P.tpsv!, TP, x; uplo = u, trans = t, diag = d)
            case!(P.tbmv!, TB, x; uplo = u, trans = t, diag = d)
            case!(P.tbsv!, TB, x; uplo = u, trans = t, diag = d)
        end
    end
    return
end

function gbmv!(T, n, kl, ku)
    AB = rnd(T, kl + ku + 1, n); x = rnd(T, n); y = rnd(T, n)
    for t in "NTC"
        case!(P.gbmv!, y, AB, x, n, kl, ku; trans = t, alpha = al(T), beta = be(T))
    end
    return
end

# ── BLAS 3 ──────────────────────────────────────────────────────────────────────────────────────────
function gemm!(T, m, n, k)
    C = rnd(T, m, n)
    for ta in "NTC", tb in "NTC"
        A = ta == 'N' ? rnd(T, m, k) : rnd(T, k, m); Bm = tb == 'N' ? rnd(T, k, n) : rnd(T, n, k)
        case!(P.gemm!, C, A, Bm; alpha = al(T), beta = be(T), transA = ta, transB = tb)
    end
    case!(P.gemm!, C, rnd(T, m, k), rnd(T, k, n))
    return
end

# `B` is n×nrhs for side L and nrhs×n for side R.
function trxm!(T, n, nrhs; diags = "NU", alphas = (one(T), al(T)))
    A = tri(T, n); BL = rnd(T, n, nrhs); BR = rnd(T, nrhs, n)
    for s in "LR", u in "UL", t in "NTC", d in diags, a in alphas
        Bm = s == 'L' ? BL : BR
        case!(P.trmm!, Bm, A; side = s, uplo = u, transA = t, diag = d, alpha = a)
        case!(P.trsm!, Bm, A; side = s, uplo = u, transA = t, diag = d, alpha = a)
    end
    return
end

function rankk!(T, n, k)
    C = rnd(T, n, n); a = al(T); b = be(T)
    A = rnd(T, n, n); BL = rnd(T, n, k); BR = rnd(T, k, n); CL = rnd(T, n, k); CR = rnd(T, k, n)
    for u in "UL"
        for t in (iscx(T) ? "NT" : "NTC"), bb in (b, zero(T))
            X = t == 'N' ? BL : BR; Y = t == 'N' ? CL : CR
            case!(P.syrk!, C, X; uplo = u, trans = t, alpha = a, beta = bb)
            case!(P.syr2k!, C, X, Y; uplo = u, trans = t, alpha = a, beta = bb)
        end
        for t in (iscx(T) ? "NC" : "NTC")
            X = t == 'N' ? BL : BR; Y = t == 'N' ? CL : CR
            case!(P.herk!, C, X; uplo = u, trans = t, alpha = 0.75, beta = 0.5)
            case!(P.her2k!, C, X, Y; uplo = u, trans = t, alpha = a, beta = 0.5)
        end
        for s in "LR"
            case!(P.symm!, s == 'L' ? CL : CR, A, s == 'L' ? BL : BR; side = s, uplo = u, alpha = a, beta = b)
            case!(P.hemm!, s == 'L' ? CL : CR, A, s == 'L' ? BL : BR; side = s, uplo = u, alpha = a, beta = b)
        end
    end
    return
end

# With a Float64 output, operands of a narrower element type are promoted into scratch.
function promote!(n)
    A = rnd(Float32, n, n); C = rnd(Float64, n, n); Tr = Float32.(tri(Float64, n)); Z = rnd(ComplexF64, n, n)
    case!(P.gemm!, C, A, A)
    case!(P.gemm!, Z, C, Z)
    case!(P.trmm!, C, Tr); case!(P.trsm!, C, Tr)
    case!(P.syrk!, C, A); case!(P.syr2k!, C, A, A)
    case!(P.symm!, C, A, A); case!(P.hemm!, Z, A, A)
    case!(P.herk!, Z, A); case!(P.her2k!, Z, A, A)
    return
end

# ── Factorizations, solves, inverses, condition numbers ─────────────────────────────────────────────
ints(n) = zeros(Int, n)
reals(T, n) = zeros(real(T), n)

function chol!(T, n, nrhs)
    A = spd(T, n); Bm = rnd(T, n, nrhs); b = rnd(T, n)
    for u in "UL"
        F = copy(A); prep(P.potrf!, F; uplo = u)
        case!(P.potrf!, A; uplo = u)
        case!(P.potrs!, F, Bm; uplo = u); case!(P.potrs!, F, b; uplo = u)
        case!(P.potri!, F; uplo = u)
        case!(P.pocon!, opnorm1(A), F; uplo = u, norm = '1')
        case!(P.pstrf!, A, ints(n), -1.0; uplo = u)
        AP = pack(A, u); FP = pack(F, u)
        case!(P.pptrf!, AP; uplo = u)
        case!(P.pptrs!, FP, Bm; uplo = u); case!(P.pptrs!, FP, b; uplo = u)
        for kd in unique((min(3, n - 1), min(n - 1, n ÷ 2)))
            AB = bandsym(A + n * I, kd, u); FB = copy(AB); prep(P.pbtrf!, FB; uplo = u)
            case!(P.pbtrf!, AB; uplo = u)
            case!(P.pbtrs!, FB, Bm; uplo = u); case!(P.pbtrs!, FB, b; uplo = u)
        end
    end
    return
end
opnorm1(A) = Float64(P._l1v(real(maximum(j -> sum(abs, view(A, :, j)), axes(A, 2)))))

function lu!(T, n, nrhs)
    A = gen(T, n, n); Bm = rnd(T, n, nrhs); b = rnd(T, n)
    for (p, q) in ((n, n), (n + n ÷ 2, n), (n, n + n ÷ 2))
        case!(P.getrf!, gen(T, p, q), ints(min(p, q)))
    end
    F = copy(A); ip = ints(n); prep(P.getrf!, F, ip)
    for t in "NTC"
        case!(P.getrs!, F, ip, Bm; trans = t); case!(P.getrs!, F, ip, b; trans = t)
    end
    case!(P.getri!, F, ip)
    for nm in "1I"
        case!(P.gecon!, opnorm1(A), F, ip; norm = nm)
    end
    Bs = Bm[:, 1:min(nrhs, 3)]                         # each column is refined and gets its own error bounds
    for t in "NTC", fact in "NEF"
        case!(P.gesvx!, fact, t, A, fact == 'F' ? F : zero(A), ip, 'N', reals(T, n), reals(T, n), Bs, zero(Bs), reals(T, size(Bs, 2)), reals(T, size(Bs, 2)))
    end
    return
end

function trisolve!(T, n, nrhs)
    A = tri(T, n); Bm = rnd(T, n, nrhs); b = rnd(T, n)
    for u in "UL", d in "NU"
        case!(P.trtri!, A; uplo = u, diag = d)
        case!(P.trcon!, A; uplo = u, diag = d, norm = '1')
        for t in "NTC"
            case!(P.trtrs!, A, Bm; uplo = u, trans = t, diag = d); case!(P.trtrs!, A, b; uplo = u, trans = t, diag = d)
            case!(P.trrfs!, u, t, d, A, Bm, Bm, reals(T, nrhs), reals(T, nrhs))
        end
    end
    return
end

function banded!(T, n, nrhs)
    Bm = rnd(T, n, nrhs); b = rnd(T, n)
    for (kl, ku) in unique(((min(2, n - 1), min(1, n - 1)), (min(n - 1, 48), min(n - 1, 40))))
        AB = rnd(T, 2kl + ku + 1, n); AB[kl + ku + 1, :] .+= T(8)
        F = copy(AB); ip = ints(n); prep(P.gbtrf!, kl, ku, n, F, ip)
        case!(P.gbtrf!, kl, ku, n, AB, ip)
        for t in "NTC"
            case!(P.gbtrs!, t, kl, ku, n, F, ip, Bm); case!(P.gbtrs!, t, kl, ku, n, F, ip, b)
        end
    end
    dl = rnd(T, n - 1); d = rnd(T, n) .+ T(4); du = rnd(T, n - 1)
    case!(P.gtsv!, dl, d, du, Bm); case!(P.gtsv!, dl, d, du, b)
    case!(P.gttrf!, dl, d, du, zeros(T, n - 2), ints(n))
    fl, fd, fu, f2, ip = copy(dl), copy(d), copy(du), zeros(T, n - 2), ints(n); prep(P.gttrf!, fl, fd, fu, f2, ip)
    for t in "NTC"
        case!(P.gttrs!, t, fl, fd, fu, f2, ip, Bm); case!(P.gttrs!, t, fl, fd, fu, f2, ip, b)
    end
    D = reals(T, n) .+ 8; E = du
    case!(P.pttrf!, D, E)
    fD, fE = copy(D), copy(E); prep(P.pttrf!, fD, fE)
    for u in "UL"
        case!(P.pttrs!, fD, fE, Bm; uplo = u); case!(P.pttrs!, fD, fE, b; uplo = u)
        case!(P.ptsv!, D, E, Bm; uplo = u)
    end
    return
end

function indefinite!(T, n, nrhs)
    Bm = rnd(T, n, nrhs); b = rnd(T, n)
    for u in "UL"
        A = symm(T, n); F = copy(A); ip = ints(n); prep(P.sytrf!, F, ip; uplo = u)
        case!(P.sytrf!, A, ip; uplo = u)
        case!(P.sytrs!, F, ip, Bm; uplo = u); case!(P.sytrs!, F, ip, b; uplo = u)
        case!(P.sytri!, F, ip; uplo = u)
        case!(P.sysv!, u, A, Bm, ip)
        case!(P.syconv!, u, F, ip, zeros(T, n))
        A = herm(T, n); F = copy(A); prep(P.hetrf!, F, ip; uplo = u)
        case!(P.hetrf!, A, ip; uplo = u)
        case!(P.hetrs!, F, ip, Bm; uplo = u); case!(P.hetrs!, F, ip, b; uplo = u)
        case!(P.hetri!, F, ip; uplo = u)
        case!(P.hesv!, u, A, Bm, ip)
    end
    return
end

# ── Orthogonal factorizations and least squares ─────────────────────────────────────────────────────
function qr!(T, m, n, nrhs)
    k = min(m, n); A = gen(T, m, n); tau = zeros(T, k)
    case!(P.geqrf!, A, tau)
    fact(f!) = (F = copy(A); t = zeros(T, k); prep(f!, F, t); (F, t))
    F, t = fact(P.geqrf!)
    case!(P.geqrf_tau_lapack!, t); prep(P.geqrf_tau_lapack!, t)
    m >= n && case!(P.qr_unblocked!, A, tau)
    Cl = rnd(T, m, nrhs); Cr = rnd(T, nrhs, m); Dl = rnd(T, n, nrhs); Dr = rnd(T, nrhs, n)
    ops = iscx(T) ? "NC" : "NT"
    if m >= n
        case!(P.orgqr!, F, t); case!(P.orgqr!, F, t, k)
    end
    for tr in ops
        case!(P.ormqr!, 'L', tr, F, t, Cl); case!(P.ormqr!, 'R', tr, F, t, Cr)
    end
    if m >= n
        case!(P.geqlf!, A, tau)
        F, t = fact(P.geqlf!); case!(P.orgql!, F, t)
        for tr in ops
            case!(P.ormql!, 'L', tr, F, t, Cl); case!(P.ormql!, 'R', tr, F, t, Cr)
        end
    end
    case!(P.gelqf!, A, tau)
    F, t = fact(P.gelqf!); m <= n && case!(P.orglq!, F, t)
    for tr in ops
        case!(P.ormlq!, 'L', tr, F, t, Dl); case!(P.ormlq!, 'R', tr, F, t, Dr)
    end
    if m <= n
        case!(P.gerqf!, A, tau)
        F, t = fact(P.gerqf!); case!(P.orgrq!, F, t)
        for tr in ops
            case!(P.ormrq!, 'L', tr, F, t, Dl); case!(P.ormrq!, 'R', tr, F, t, Dr)
        end
        case!(P.tzrzf!, A, tau)
        F, t = copy(A), zeros(T, k)
        if T <: B.BlasFloat
            prep(P.tzrzf!, F, t)
            for tr in ops
                case!(P.ormrz!, 'L', tr, F, t, Dl); case!(P.ormrz!, 'R', tr, F, t, Dr)
            end
        end
    end
    case!(P.geqp3!, A, ints(n), tau)
    X = rnd(T, max(m, n), nrhs)
    for tr in ops
        case!(P.gels!, tr, A, X)
    end
    case!(P.gelsy!, A, X, ints(n), 1.0e-6)
    case!(P.gelsd!, A, X, 1.0e-6, reals(T, k))
    if m >= n
        p = max(1, n ÷ 3)
        case!(P.gglse!, A, rnd(T, m), gen(T, p, n), rnd(T, p), zeros(T, n))
    end
    return
end

# The compact-WY kernels take a panel with an explicit unit diagonal.
function wy!(T, m, bs, nc)
    V = rnd(T, m, bs)
    for j in 1:bs, i in 1:j
        V[i, j] = i == j ? one(T) : zero(T)
    end
    Tm = zeros(T, bs, bs); tau = fill(T(0.5), bs); C = rnd(T, m, nc)
    case!(P.wy_t!, Tm, V, tau, zeros(T, bs, bs))
    ws = P.WYApplyWorkspace{T}(m, bs, nc)
    for t in "NT"
        case!(P.wy_apply!, t, C, V, Tm, ws)
    end
    return
end

# ── SVD ─────────────────────────────────────────────────────────────────────────────────────────────
function svd!(T, m, n)
    A = rnd(T, m, n); k = min(m, n); R = real(T)
    for full in (false, true)
        case!(P.gesvd!, A, zeros(T, m, full ? m : k), zeros(R, k), zeros(T, full ? n : k, n); full_u = full, full_v = full)
    end
    case!(P.gesvd_vals!, A, zeros(R, k))
    T === Float64 && m >= n && case!(P.gebrd_vals!, A, zeros(n), zeros(n))
    if m >= n
        for f in (P.gebrd!, P.gebd2!)
            case!(f, A, zeros(R, n), zeros(R, n), zeros(T, n), zeros(T, n))
        end
        if T === Float64 || iscx(T) && T <: B.BlasFloat
            ws = P._svdws(T); P._svd_grow_bidiag!(ws, m, n)
            case!(P.gebrd!, A, zeros(R, n), zeros(R, n), zeros(T, n), zeros(T, n), ws)
        end
    end
    return
end

function bidiag!(T, n)
    R = real(T); d = abs.(rnd(R, n)) .+ 1; e = rnd(R, n - 1); Id = Matrix{T}(I, n, n)
    if iscx(T)
        for u in "UL"
            case!(P.bdsqr!, u, d, e, Id, Id, Id)
            case!(P.bdsqr!, u, d, e, zeros(T, n, 0), zeros(T, 0, n), zeros(T, n, 0))
        end
    else
        case!(P.bdsqr!, d, e, Id, Id)
        case!(P.bdsqr!, d, e, nothing, nothing)
        case!(P.bdsdc!, d, e, zeros(T, n, n), zeros(T, n, n))
        if T === Float64
            ws = P._svdws(); P._svd_grow_dc!(ws, n)
            case!(P.bdsdc!, d, e, zeros(T, n, n), zeros(T, n, n), ws)
        end
    end
    return
end

function gsvd!(T, m, p, n)
    A = rnd(T, m, n); Bm = rnd(T, p, n); R = real(T)
    for (u, v, q) in (('U', 'V', 'Q'), ('N', 'N', 'N'))
        case!(P.ggsvd!, u, v, q, A, Bm, zeros(T, m, m), zeros(T, p, p), zeros(T, n, n), zeros(R, n), zeros(R, n), zeros(T, n, n))
    end
    return
end

# ── Symmetric and tridiagonal eigenproblems ─────────────────────────────────────────────────────────
function symeig!(T, n)
    R = real(T); A = herm(T, n); S = spd(T, n)
    f! = iscx(T) ? P.hegvd! : P.sygvd!
    for it in 1:3, j in "NV", u in "UL"
        case!(f!, it, j, u, A, S, zeros(R, n))
    end
    V = tril(rnd(T, n, n) ./ T(n)); tau = fill(T(0.5), n - 1)
    case!(iscx(T) ? P.ungtr! : P.orgtr!, 'L', V, tau, zeros(T, n, n))
    iscx(T) && return
    d = rnd(T, n); e = rnd(T, n - 1)
    for (r, il, iu) in (('A', 0, 0), ('V', 0, 0), ('I', 1, max(1, n ÷ 2))), o in "BE"
        case!(P.stebz!, r, o, T(-1), T(1), il, iu, zero(T), d, e, zeros(T, n), ints(n), ints(n))
    end
    if T <: AbstractFloat
        w, ib, is, _ = DRY[] ? (zeros(T, n), ints(n), [n], 0) : P.stebz!('A', 'B', zero(T), zero(T), 0, 0, zero(T), copy(d), copy(e))
        isp = ints(n); isp[1:length(is)] .= is
        case!(P.stein!, d, e, w, ib, isp, zeros(T, n, length(w)))
    end
    return
end

# ── Nonsymmetric and generalized eigenproblems ──────────────────────────────────────────────────────
function eig!(T, n)
    R = real(T); C = Complex{R}; A = rnd(T, n, n); Z0 = zeros(T, n, n); none = zeros(T, n, 0)
    for j in "BNPS"
        case!(P.gebal!, A, zeros(R, n); job = j)
    end
    H = copy(A); sc = zeros(R, n); ilo, ihi = DRY[] ? (1, n) : P.gebal!(H, sc; job = 'B')
    for s in "LR"
        case!(P.gebak!, 'B', s, ilo, ihi, sc, Z0)
    end
    tau = zeros(T, n - 1)
    case!(P.gehrd!, A, 1, n, tau)
    H = copy(A); prep(P.gehrd!, H, 1, n, tau)
    case!(P.orghr!, H, 1, n, tau); case!(P.unghr!, H, 1, n, tau)
    for s in "LR", t in (iscx(T) ? "NC" : "NT")
        case!(P.ormhr!, s, t, 1, n, H, tau, A)
    end
    Hu = triu(H, -1); Q = copy(H); prep(P.orghr!, Q, 1, n, tau)
    wh = iscx(T) ? zeros(T, n) : zeros(C, n)
    for (j, c) in (('E', 'N'), ('S', 'N'), ('S', 'I'), ('S', 'V'))
        case!(P.hseqr!, j, c, Hu, 1, n, wh, Q)
    end
    for v in "NV"
        if iscx(T)
            case!(P.geev!, 'N', v, A, wh, none, Z0, zeros(R, n))
        else
            case!(P.geev!, 'N', v, A, zeros(T, n), zeros(T, n), none, Z0, zeros(R, n))
        end
        case!(P.gees!, v, A, zeros(C, n), Z0, zeros(R, n))
    end
    T <: Dual && return                                # the rest starts from a Schur form of the element type
    S = copy(A); VS = zeros(T, n, n); prep(P.gees!, 'V', S, zeros(C, n), VS, zeros(R, n))
    for h in "AB"
        case!(P.trevc!, 'R', h, S, none, VS)
    end
    for q in "NV"
        case!(P.trexc!, q, S, VS, n, 1)
        for j in "NEVB"
            case!(P.trsen!, j, q, [i > n ÷ 2 for i in 1:n], S, VS, zeros(C, n))
        end
    end
    for ta in (iscx(T) ? "NC" : "NTC"), tb in (iscx(T) ? "NC" : "NTC"), sg in (1, -1)
        case!(P.trsyl!, ta, tb, sg, S, S + 9I, A)
    end
    return
end

function geneig!(T, n)
    R = real(T); C = Complex{R}; A = rnd(T, n, n); Bm = gen(T, n, n); Id = Matrix{T}(I, n, n); none = zeros(T, n, 0)
    al_() = zeros(iscx(T) ? T : C, n)
    Bt = triu(Bm)
    for (q, z) in (('N', 'N'), ('I', 'I'), ('V', 'V'))
        case!(P.gghrd!, q, z, A, Bt, Id, Id)
    end
    H, Tm, Q, Z = copy(A), copy(Bt), copy(Id), copy(Id); prep(P.gghrd!, 'I', 'I', H, Tm, Q, Z)
    for (j, q, z) in (('E', 'N', 'N'), ('S', 'V', 'V'), ('S', 'I', 'I'))
        case!(P.hgeqz!, j, q, z, H, Tm, al_(), zeros(T, n), Q, Z)
    end
    for v in "NV"
        if iscx(T)
            case!(P.ggev!, 'N', v, A, Bm, zeros(T, n), zeros(T, n), none, Id)
        else
            case!(P.ggev!, 'N', v, A, Bm, zeros(T, n), zeros(T, n), zeros(T, n), none, Id)
        end
    end
    case!(P.gges!, 'V', 'V', A, Bm, al_(), zeros(T, n), Id, Id)
    S, Pm, _, _, Ql, Zr = DRY[] ? (A, Bm, 0, 0, Id, Id) : P.gges!('V', 'V', copy(A), copy(Bm))
    for h in "AB"
        case!(P.tgevc!, 'R', h, S, Pm, none, Zr)
    end
    # tgsen! has no method below its entry for dual numbers: it throws a MethodError for them.
    T <: Dual || case!(P.tgsen!, [i > n ÷ 2 for i in 1:n], S, Pm, Ql, Zr, al_(), zeros(T, n))
    return
end

# ── The forms that return new arrays ────────────────────────────────────────────────────────────────
# Each of these has a form above that writes into arrays of the caller. What is checked here is that the
# returned arrays are ALL it allocates: `bytes` of the row is the count beyond those arrays.
function fresh!(f, args0...; kw...)
    args = map(lay, args0); T = eltof(args)
    tt = Tuple{map(Core.Typeof, args)...}
    hasmethod(f, tt) || return
    push!(HIT, string(which(f, tt)))
    DRY[] && return
    what = "$(WHERE[]) $(fname(f)) $(tname(T)) returns new arrays"
    try
        out = f(map(x -> x isa AbstractArray ? copy(x) : x, args)...; kw...)
        news = Tuple(x for x in (out isa Tuple ? out : (out,)) if x isa Array)
        inputs = count(x -> x isa Array, args)
        saved = map(copyarg, args)
        again = step!(f, args, NamedTuple(kw), saved)
        fresh = Tuple(x for x in (again isa Tuple ? again : (again,)) if x isa Array && !any(a -> a === x, args))
        isempty(fresh) && error("returned no new array")
        r = SM.allocated_bytes(step!, (f, args, NamedTuple(kw), saved); warmups = 1, windows = 2)
        # `resize!` leaves a returned vector shorter than the memory behind it.
        ref = SM.allocated_bytes(map, (y -> y isa Vector ? similar(y, length(y.ref.mem)) : similar(y), fresh); warmups = 1, windows = 1)
        push!(ROWS, Row(what, max(0, r.bytes - ref.bytes), r.noise, false, "$(r.bytes) bytes, $(ref.bytes) in $(length(fresh)) of $(length(news)) returned arrays, $inputs inputs"))
    catch e
        push!(ROWS, Row(what, -1, 0, false, first(sprint(showerror, e), 200)))
    end
    return
end

function returns_new!(T, n)
    R = real(T); A = gen(T, n, n); Bm = gen(T, n, n); X = rnd(T, n, 2); ip = ints(n); S = spd(T, n)
    for f in (P.getrf!, P.geqrf!, P.gelqf!, P.geqlf!, P.gerqf!, P.geqp3!, P.gebal!, P.gehrd!)
        fresh!(f, A)
    end
    (T === Float64 || iscx(T)) && fresh!(P.gesvd!, A)
    fresh!(P.gesvd!, A; want_vectors = false)
    fresh!(P.getrf!, P.DEFAULT_BACKEND, A); fresh!(P.geqrf!, P.DEFAULT_BACKEND, A); fresh!(P.gesvd!, P.DEFAULT_BACKEND, A; want_vectors = false)
    fresh!(P.pstrf!, S, -1.0)
    fresh!(P.gelsd!, A, X, 1.0e-6)
    fresh!(P.gglse!, A, rnd(T, n), gen(T, 3, n), rnd(T, 3))
    fresh!(P.gbtrf!, 2, 1, n, rnd(T, 6, n))
    fresh!(P.sysv!, 'L', symm(T, n), X); fresh!(P.hesv!, 'L', herm(T, n), X)
    F = symm(T, n); prep(P.sytrf!, F, ip); fresh!(P.syconv!, 'L', F, ip)
    fresh!(P.gesvx!, 'N', 'N', A, zero(A), ip, 'N', reals(T, n), reals(T, n), X)
    fresh!(P.trrfs!, 'U', 'N', 'N', tri(T, n), X, X); fresh!(P.trrfs!, 'U', 'N', 'N', tri(T, n), X, X, reals(T, 2))
    fresh!(P.geev!, 'N', 'V', A); fresh!(P.gees!, 'V', A)
    fresh!(iscx(T) ? P.hegvd! : P.sygvd!, 1, 'V', 'L', herm(T, n), S)
    fresh!(iscx(T) ? P.ungtr! : P.orgtr!, 'L', A, zeros(T, n - 1))
    fresh!(P.ggsvd!, 'U', 'V', 'Q', A, Bm)
    fresh!(P.ggev!, 'N', 'V', A, Bm); fresh!(P.gges!, 'V', 'V', A, Bm)
    if T <: Real
        fresh!(P.stebz!, 'A', 'B', zero(T), zero(T), 0, 0, zero(T), rnd(T, n), rnd(T, n - 1))
        d, e = rnd(T, n), rnd(T, n - 1); w, ib, is, _ = DRY[] ? (zeros(T, n), ints(n), [n], 0) : P.stebz!('A', 'B', zero(T), zero(T), 0, 0, zero(T), copy(d), copy(e))
        fresh!(P.stein!, d, e, w, ib, is)
    end
    T <: Dual && return
    sel = [i > n ÷ 2 for i in 1:n]
    Sc = copy(A); VS = zeros(T, n, n); prep(P.gees!, 'V', Sc, zeros(Complex{R}, n), VS, zeros(R, n))
    fresh!(P.trsen!, 'B', 'V', sel, Sc, VS)
    Sg, Pg, _, _, Q, Z = DRY[] ? (A, Bm, 0, 0, VS, VS) : P.gges!('V', 'V', copy(A), copy(Bm))
    fresh!(P.tgsen!, sel, Sg, Pg, Q, Z)
    return
end

# ── The C entries ───────────────────────────────────────────────────────────────────────────────────
# Every entry that `activate()` registers is called through a wrapper that reads the allocation counter
# around it, so the callers below may allocate as they like (LinearAlgebra's wrappers do). Most calls go
# through libblastrampoline and LinearAlgebra, workspace queries included; `raw!` calls the entries
# LinearAlgebra has no wrapper for, with every argument by reference.
const C_BYTES = Int[]
const C_CALLS = Int[]
const C_WRAP = Dict{String, Tuple{Function, Vector{Any}}}()

centry(name) = getfield(P, Symbol(name, endswith(name, "_") ? "64_" : "64_"))

function c_install!()
    P.activate()
    names = first.(P._LBT_REGISTRARS)
    append!(empty!(C_BYTES), zeros(Int, length(names))); append!(empty!(C_CALLS), zeros(Int, length(names)))
    for (i, name) in enumerate(names)
        f = centry(name); types = collect(only(methods(f)).sig.parameters)[2:end]
        ret = only(Base.return_types(f, Tuple(types))); a = [Symbol(:a, j) for j in eachindex(types)]
        w = Symbol(:counted_, name)
        Core.eval(
            Measured, quote
                function $w($((:($x::$t) for (x, t) in zip(a, types))...))
                    b0 = Base.gc_bytes()
                    r = $f($(a...))
                    $C_BYTES[$i] = max($C_BYTES[$i], Int(Base.gc_bytes() - b0))
                    $C_CALLS[$i] += 1
                    return r
                end
            end
        )
        ptr = Core.eval(Measured, :(@cfunction($w, $ret, ($(types...),))))
        iszero(B.lbt_set_forward(name, ptr, B.LBT_INTERFACE_ILP64, B.LBT_COMPLEX_RETSTYLE_NORMAL, B.LBT_F2C_PLAIN)) ||
            error("cannot forward $name")
        C_WRAP[name] = (@invokelatest(getfield(Measured, w)), types)
    end
    return
end

const C_HIT = Set{String}()
function c!(g::G, label) where {G}
    names = first.(P._LBT_REGISTRARS); note = ""; j0 = jobs()
    fill!(C_CALLS, 0)
    try
        g()                                   # the first call may grow the pools
        fill!(C_BYTES, 0); g(); g()
    catch e
        note = first(sprint(showerror, e), 200)
        push!(ROWS, Row("$(WHERE[]) C $label", -1, 0, false, note))
    end
    for i in eachindex(names)
        iszero(C_CALLS[i]) && continue
        push!(C_HIT, names[i])
        isempty(note) && push!(ROWS, Row("$(WHERE[]) C $(names[i]) $label", C_BYTES[i], 0, jobs() != j0, ""))
    end
    return
end

byref(x::AbstractChar) = Ref(UInt8(x)); byref(x::Integer) = Ref(Int64(x)); byref(x) = Ref(x); byref(x::AbstractArray) = x
function raw!(name, args...)
    f, types = C_WRAP[name]
    refs = map(byref, args)
    GC.@preserve refs begin
        ptrs = Any[
            i > length(refs) ? Clong(1) : t <: Ptr ? Base.unsafe_convert(t, refs[i] isa Array ? pointer(refs[i]) : Base.unsafe_convert(Ptr{eltype(refs[i])}, refs[i])) : args[i]
                for (i, t) in enumerate(types)
        ]
        Base.invokelatest(f, ptrs...)
    end
    return
end

pre(T) = T === Float32 ? "s" : T === Float64 ? "d" : T === ComplexF32 ? "c" : "z"

function c_blas!(T, n)
    p = pre(T); cx = iscx(T); R = real(T); a = al(T); b = be(T); at = "n=$n"
    x = rnd(T, n); y = rnd(T, n); A = rnd(T, n, n); Tr = tri(T, n); X = rnd(T, n, n); Y = rnd(T, n, n)
    for inc in (1, 2)
        m = inc == 1 ? n : cld(n, 2)
        c!("$at inc=$inc") do
            raw!(p * "axpy_", m, a, x, inc, y, inc); raw!(p * "axpby_", m, a, x, inc, b, y, inc)
            raw!(p * "scal_", m, a, x, inc); raw!(p * "copy_", m, x, inc, y, inc); raw!(p * "swap_", m, x, inc, y, inc)
            raw!((cx ? (T === ComplexF32 ? "scnrm2_" : "dznrm2_") : p * "nrm2_"), m, x, inc)
            raw!((cx ? (T === ComplexF32 ? "scasum_" : "dzasum_") : p * "asum_"), m, x, inc)
            raw!("i" * p * "amax_", m, x, inc)
            if cx
                for op in ("dotu", "dotc")
                    raw!(p * op * "_", m, x, inc, y, inc); raw!("cblas_" * p * op * "_sub", m, x, inc, y, inc, zeros(T, 1))
                end
            else
                raw!(p * "dot_", m, x, inc, y, inc); raw!("cblas_" * p * "dot", m, x, inc, y, inc)
            end
        end
    end
    k = min(n - 1, 5); AB = rnd(T, 2k + 1, n)
    for t in "NTC"
        c!("$t $at") do
            B.gemv!(t, a, A, x, b, y); B.gbmv!(t, n, k, k, a, AB, x, b, y)
        end
        for t2 in "NTC"
            c!(() -> B.gemm!(t, t2, a, A, X, b, Y), "$t$t2 $at")
        end
    end
    c!(at) do
        B.ger!(a, x, y, A)
        cx && raw!(p * "geru_", n, n, a, x, 1, y, 1, A, n)
        raw!(cx ? p * "gerc_" : p * "ger_", n, n, a, x, 1, y, 1, A, n)
    end
    for u in "UL"
        AP = pack(A, u); TP = pack(Tr, u); TB = bandsym(Tr, k, u); SB = bandsym(A, k, u)
        c!("$u $at") do
            B.symv!(u, a, A, x, b, y)
            cx && B.hemv!(u, a, A, x, b, y)
            raw!(p * (cx ? "hpmv_" : "spmv_"), u, n, a, AP, x, 1, b, y, 1)
            raw!(p * (cx ? "hbmv_" : "sbmv_"), u, n, k, a, SB, k + 1, x, 1, b, y, 1)
            raw!(p * (cx ? "hpr_" : "spr_"), u, n, R(0.5), x, 1, AP); raw!(p * (cx ? "hpr2_" : "spr2_"), u, n, a, x, 1, y, 1, AP)
            for s in "LR"
                B.symm!(s, u, a, A, X, b, Y); cx && B.hemm!(s, u, a, A, X, b, Y)
            end
            for t in (cx ? "NT" : "NT")
                B.syrk!(u, t, a, X, b, Y); B.syr2k!(u, t, a, A, X, b, Y)
            end
            if cx
                for t in "NC"
                    B.herk!(u, t, R(0.5), X, R(0.5), Y); B.her2k!(u, t, a, A, X, R(0.5), Y)
                end
            end
        end
        for t in "NTC", d in "NU"
            c!("$u$t$d $at") do
                copyto!(x, y); copyto!(Y, X)
                B.trmv!(u, t, d, Tr, x); B.trsv!(u, t, d, Tr, x)
                for (op, ld, M) in (("tpmv_", 0, TP), ("tpsv_", 0, TP), ("tbmv_", k + 1, TB), ("tbsv_", k + 1, TB))
                    ld == 0 ? raw!(p * op, u, t, d, n, M, x, 1) : raw!(p * op, u, t, d, n, k, M, ld, x, 1)
                end
                for s in "LR"
                    B.trmm!(s, u, t, d, a, Tr, Y); B.trsm!(s, u, t, d, a, Tr, Y)
                end
            end
        end
    end
    return
end

function c_lapack!(T, n)
    p = pre(T); cx = iscx(T); R = real(T); at = "n=$n"; tc = cx ? 'C' : 'T'
    A = gen(T, n, n); S = spd(T, n); H = herm(T, n); Sy = symm(T, n); Tr = tri(T, n); X = rnd(T, n, 3); b = rnd(T, n)
    c!(at) do
        L.gesv!(copy(A), copy(X)); L.posv!('L', copy(S), copy(X)); L.posv!('U', copy(S), copy(X))
        F, ip, _ = L.getrf!(copy(A))
        for t in ('N', 'T', 'C')
            L.getrs!(t, F, ip, copy(X))
        end
        L.gecon!('1', F, opnorm(A, 1)); L.gecon!('I', F, opnorm(A, 1)); L.getri!(copy(F), ip)
        L.gesvx!(copy(A), copy(X))
        for t in ('N', 'T', 'C')
            L.gesvx!('N', t, copy(A), zero(A), zeros(Int, n), 'N', zeros(R, n), zeros(R, n), copy(X))
        end
    end
    for u in "UL"
        c!("$u $at") do
            F, _ = L.potrf!(u, copy(S)); L.potrs!(u, F, copy(X)); L.potri!(u, copy(F)); raw!(p * "pocon_", u, n, F, n, opnorm(S, 1), zeros(R, 1), zeros(T, 3n), zeros(Int, n), 0)
            L.pstrf!(u, copy(S), R(-1))
            for d in ('N', 'U')
                L.trtri!(u, d, copy(Tr)); L.trcon!('1', u, d, Tr); L.trcon!('I', u, d, Tr)
                for t in ('N', 'T', 'C')
                    L.trtrs!(u, t, d, Tr, copy(X)); L.trrfs!(u, t, d, Tr, copy(X), copy(X))
                end
            end
            FS, ip, _ = L.sytrf!(u, copy(Sy)); L.sytrs!(u, FS, ip, copy(X)); L.sytri!(u, copy(FS), ip); L.sysv!(u, copy(Sy), copy(X))
            L.syconv!(u, copy(FS), ip)
            L.syevr!('V', 'A', u, copy(H), zero(R), zero(R), 0, 0, R(-1)); L.syevr!('N', 'A', u, copy(H), zero(R), zero(R), 0, 0, R(-1))
            L.syevr!('V', 'I', u, copy(H), zero(R), zero(R), 1, n - 1, R(-1)); L.syevr!('V', 'V', u, copy(H), R(-2), R(2), 0, 0, R(-1))
            L.syev!('V', u, copy(H)); L.syev!('N', u, copy(H)); L.syevd!('V', u, copy(H)); L.syevd!('N', u, copy(H))
            for it in 1:3, j in ('N', 'V')
                L.sygvd!(it, j, u, copy(H), copy(S))
            end
            if cx
                FH, iph, _ = L.hetrf!(u, copy(H)); L.hetrs!(u, FH, iph, copy(X)); L.hetri!(u, copy(FH), iph); L.hesv!(u, copy(H), copy(X))
            end
            L.lacpy!(similar(A), A, u); L.lacpy!(similar(A), A, 'N')
        end
        c!("tridiagonalization $u $at") do
            V, tau, _, _ = L.hetrd!(u, copy(H)); L.orgtr!(u, copy(V), tau)
            for s in ('L', 'R'), t in ('N', tc)
                L.ormtr!(s, u, t, V, tau, copy(A))
            end
        end
        c!("band and packed $u $at") do
            k = min(n - 1, 5); AB = bandsym(S + n * I, k, u); AP = pack(S, u)
            raw!(p * "pbtrf_", u, n, k, AB, k + 1, 0); raw!(p * "pbtrs_", u, n, k, 3, AB, k + 1, copy(X), n, 0)
            raw!(p * "pptrf_", u, n, AP, 0); raw!(p * "pptrs_", u, n, 3, AP, copy(X), n, 0)
        end
    end
    for (kl, ku) in ((min(2, n - 1), min(1, n - 1)), (min(n - 1, 40), min(n - 1, 40)))
        c!("kl=$kl ku=$ku $at") do
            AB = rnd(T, 2kl + ku + 1, n); AB[kl + ku + 1, :] .+= T(8)
            F, ip = L.gbtrf!(kl, ku, n, AB)
            for t in ('N', 'T', 'C')
                L.gbtrs!(t, kl, ku, n, F, ip, copy(X))
            end
        end
    end
    dl = rnd(T, n - 1); d = rnd(T, n) .+ T(4); du = rnd(T, n - 1); D = zeros(R, n) .+ 8
    c!("tridiagonal $at") do
        L.gtsv!(copy(dl), copy(d), copy(du), copy(X))
        f = L.gttrf!(copy(dl), copy(d), copy(du))
        for t in ('N', 'T', 'C')
            L.gttrs!(t, f..., copy(X))
        end
        fd, fe = L.pttrf!(copy(D), copy(du)); cx ? (L.pttrs!('U', fd, fe, copy(X)); L.pttrs!('L', fd, fe, copy(X))) : L.pttrs!(fd, fe, copy(X))
        L.ptsv!(copy(D), copy(du), copy(X))
        if !cx
            L.stev!('V', copy(d), copy(du)); L.stev!('N', copy(d), copy(du))
            for j in ('N', 'V')
                L.stegr!(j, 'A', copy(d), copy(du), zero(T), zero(T), 0, 0); L.stegr!(j, 'I', copy(d), copy(du), zero(T), zero(T), 1, n - 1)
            end
            w, ib, is = L.stebz!('A', 'B', zero(T), zero(T), 0, 0, zero(T), copy(d), copy(du)); L.stein!(copy(d), copy(du), w, ib, is)
        end
    end
    for (m, k) in ((n, n), (n + n ÷ 2, n), (n, n + n ÷ 2))
        M = gen(T, m, k); q = min(m, k); Xl = rnd(T, max(m, k), 3)
        c!("qr $(m)x$k") do
            V, t = L.geqrf!(copy(M)); m >= k && L.orgqr!(copy(V), t)
            Vl, tl = L.gelqf!(copy(M)); m <= k && L.orglq!(copy(Vl), tl)
            for tr in ('N', tc)
                L.ormqr!('L', tr, V, t, rnd(T, m, 3)); L.ormqr!('R', tr, V, t, rnd(T, 3, m))
                L.ormlq!('L', tr, Vl, tl, rnd(T, k, 3)); L.ormlq!('R', tr, Vl, tl, rnd(T, 3, k))
                raw!(p * "gels_", tr, m, k, 3, copy(M), m, copy(Xl), max(m, k), zeros(T, 1), 1, 0)
            end
            L.geqp3!(copy(M)); L.gelsy!(copy(M), Xl[1:m, :], R(1.0e-4)); L.gelsd!(copy(M), Xl[1:m, :], R(1.0e-4))
            nb = min(q, 8); G, Tq = L.geqrt!(copy(M), zeros(T, nb, q)); L.gemqrt!('L', tc, G, Tq, rnd(T, m, 3)); L.gemqrt!('R', 'N', G, Tq, rnd(T, 3, m))
            if m >= k
                Vq, tq = L.geqlf!(copy(M)); L.orgql!(copy(Vq), tq)
                for tr in ('N', tc)
                    L.ormql!('L', tr, Vq, tq, rnd(T, m, 3)); L.ormql!('R', tr, Vq, tq, rnd(T, 3, m))
                end
                L.gglse!(copy(M), rnd(T, m), gen(T, 2, k), rnd(T, 2))
            end
            if m <= k
                Vr, tr_ = L.gerqf!(copy(M)); L.orgrq!(copy(Vr), tr_); Vz, tz = L.tzrzf!(copy(M))
                for tr in ('N', tc)
                    L.ormrq!('L', tr, Vr, tr_, rnd(T, k, 3)); L.ormrq!('R', tr, Vr, tr_, rnd(T, 3, k))
                    L.ormrz!('L', tr, Vz, tz, rnd(T, k, 3)); L.ormrz!('R', tr, Vz, tz, rnd(T, 3, k))
                end
            end
            for j in ('N', 'S', 'A', 'O')
                L.gesdd!(j, copy(M))
            end
            for (ju, jv) in (('N', 'N'), ('S', 'S'), ('A', 'A'), ('O', 'S'), ('S', 'O'))
                L.gesvd!(ju, jv, copy(M))
            end
            L.ggsvd3!('U', 'V', 'Q', copy(M), gen(T, k, k))
            U_, V_, Q_ = zeros(T, m, m), zeros(T, k, k), zeros(T, k, k)
            ggargs = Any['U', 'V', 'Q', m, k, k, 0, 0, copy(M), m, gen(T, k, k), k, zeros(R, k), zeros(R, k), U_, m, V_, k, Q_, k, zeros(T, max(3k, m, k) + k)]
            cx && push!(ggargs, zeros(R, 2k))
            raw!(p * "ggsvd_", ggargs..., zeros(Int, k), 0)
        end
    end
    c!("reflector $at") do
        v = rnd(T, n); tau = L.larfg!(v); v[1] = 1; L.larf!('L', v, tau, copy(A)); L.larf!('R', v, tau, copy(A))
        z = zero(R); L.laic1!(1, rnd(T, n), R(1), rnd(T, n), T(1)); L.laic1!(2, rnd(T, n), R(1), rnd(T, n), T(1))
    end
    c!("bidiagonal $at") do
        L.gebrd!(copy(A)); Id = Matrix{T}(I, n, n); dr = abs.(rnd(R, n)) .+ 1; er = rnd(R, n - 1)
        for u in ('U', 'L')
            L.bdsqr!(u, copy(dr), copy(er), copy(Id), copy(Id), zeros(T, n, 0))
            cx || (L.bdsdc!(u, 'I', copy(dr), copy(er)); L.bdsdc!(u, 'N', copy(dr), copy(er)))
        end
    end
    M = rnd(T, n, n); Bm = gen(T, n, n)
    c!("eigen $at") do
        G = copy(M); ilo, ihi, sc = L.gebal!('B', G); L.gebak!('B', 'R', ilo, ihi, sc, copy(M))
        V, tau = L.gehrd!(copy(M)); Q = L.orghr!(1, n, copy(V), tau)
        for s in ('L', 'R'), t in ('N', tc)
            L.ormhr!(s, t, 1, n, V, tau, copy(M))
        end
        for (j, z) in (('E', 'N'), ('S', 'V'), ('S', 'I'))
            L.hseqr!(j, z, 1, n, triu(V, -1), copy(Q))
        end
        L.geev!('N', 'V', copy(M)); L.geev!('N', 'N', copy(M))
        L.geevx!('B', 'N', 'V', 'N', copy(M)); L.geevx!('N', 'N', 'N', 'N', copy(M))
        L.gees!('N', copy(M)); Sc, VS = L.gees!('V', copy(M))
        L.trevc!('R', 'A', ones(Int, n), copy(Sc)); L.trevc!('R', 'B', ones(Int, n), copy(Sc), similar(Sc), copy(VS))
        L.trexc!('V', n, 1, copy(Sc), copy(VS)); L.trexc!('N', n, 1, copy(Sc), copy(VS))
        for j in ('N', 'E', 'V', 'B')
            L.trsen!(j, 'V', [Int(i > n ÷ 2) for i in 1:n], copy(Sc), copy(VS))
        end
        for ta in ('N', tc), tb in ('N', tc)
            L.trsyl!(ta, tb, Sc, Sc + 9I, copy(M))
        end
    end
    c!("generalized eigen $at") do
        L.ggev!('N', 'V', copy(M), copy(Bm)); L.ggev3!('N', 'V', copy(M), copy(Bm)); L.ggev3!('N', 'N', copy(M), copy(Bm))
        L.gges!('V', 'V', copy(M), copy(Bm)); r = L.gges3!('V', 'V', copy(M), copy(Bm))
        Q, Z = r[end - 1], r[end]; Sg, Pg = r[1], r[2]
        L.tgsen!([Int(i > n ÷ 2) for i in 1:n], copy(Sg), copy(Pg), copy(Q), copy(Z))
    end
    return
end

# ── The whole table ─────────────────────────────────────────────────────────────────────────────────
# The parts of the table take one group of builders each.
const GROUPS = (
    "blas" => ("blas1!", "blas2!", "blas2sq!", "gbmv!", "gemm!", "trxm!", "rankk!", "promote!"),
    "solve" => ("chol!", "lu!", "trisolve!", "banded!", "indefinite!"),
    "qr" => ("qr!", "wy!"),
    "svd" => ("svd!", "bidiag!", "gsvd!"),
    "eigen" => ("symeig!", "eig!"),
    "pencil" => ("geneig!",),
    "forms" => ("alternating!", "returns_new!"),
    "C" => ("c_blas!", "c_lapack!"),
)
const GROUP = Ref("")              # "": all of them
# Runs `g`, which calls the builder named first in `what`, if that builder is in the current group.
function guarded(g::G, what) where {G}
    isempty(GROUP[]) || first(split(what)) in Dict(GROUPS)[GROUP[]] || return
    try
        g()
    catch e
        push!(ROWS, Row("$(WHERE[]) $what", -1, 0, false, "building the operands: " * first(sprint(showerror, e), 200)))
    end
    return
end

function native!(T, n)
    WHERE[] = "$(P.get_num_threads()) thread(s)"
    guarded(() -> blas1!(T, n), "blas1! $T"); guarded(() -> blas2!(T, n, n), "blas2! $T"); guarded(() -> blas2!(T, 2n, 3), "blas2! $T")
    guarded(() -> blas2sq!(T, n), "blas2sq! $T"); guarded(() -> gbmv!(T, n, min(2, n - 1), min(3, n - 1)), "gbmv! $T")
    n > 40 && guarded(() -> gbmv!(T, n, 30, 30), "gbmv! $T")
    guarded(() -> gemm!(T, n, n, n), "gemm! $T"); guarded(() -> gemm!(T, 3n, 3, n), "gemm! $T")
    guarded(() -> trxm!(T, n, n), "trxm! $T"); guarded(() -> trxm!(T, n, 3), "trxm! $T")
    guarded(() -> rankk!(T, n, n), "rankk! $T"); guarded(() -> rankk!(T, n, 3), "rankk! $T")
    guarded(() -> chol!(T, n, 3), "chol! $T"); guarded(() -> lu!(T, n, 3), "lu! $T"); guarded(() -> trisolve!(T, n, 3), "trisolve! $T")
    guarded(() -> banded!(T, n, 3), "banded! $T"); guarded(() -> indefinite!(T, n, 3), "indefinite! $T")
    for (p, q) in ((n, n), (n + n ÷ 2, n), (n, n + n ÷ 2))
        guarded(() -> qr!(T, p, q, 3), "qr! $T"); guarded(() -> svd!(T, p, q), "svd! $T")
    end
    guarded(() -> wy!(T, 3n, min(n, 16), n), "wy! $T")
    guarded(() -> bidiag!(T, n), "bidiag! $T"); guarded(() -> gsvd!(T, n, n, n), "gsvd! $T"); guarded(() -> gsvd!(T, n + 3, n - 1, n), "gsvd! $T")
    guarded(() -> symeig!(T, n), "symeig! $T"); guarded(() -> eig!(T, n), "eig! $T"); guarded(() -> geneig!(T, n), "geneig! $T")
    return
end

# The largest sizes: 512 is a leading dimension at which every column maps to the same cache sets, which
# is where `getrf!` works in a padded copy; the vectors pass the pool's admission size; 300 is past the
# order at which the Schur iteration turns to multishift sweeps.
function large!(T)
    n = 512; WINDOWS[] = 1
    guarded(() -> blas1!(T, 600_000), "blas1! $T"); guarded(() -> blas2!(T, 1024, 1024), "blas2! $T")
    guarded(() -> blas2sq!(T, 1024), "blas2sq! $T"); guarded(() -> gbmv!(T, 1 << 15, 5, 5), "gbmv! $T")
    guarded(() -> gemm!(T, n, n, n), "gemm! $T"); guarded(() -> trxm!(T, n, n; diags = "N", alphas = (al(T),)), "trxm! $T"); guarded(() -> trxm!(T, n, 3; diags = "N"), "trxm! $T")
    s = clamp(2 * P._STRASSEN_MIN, 1024, 2048)
    guarded(() -> case!(P.gemm!, zeros(T, s, s), rnd(T, s, s), rnd(T, s, s)), "gemm! $T")
    guarded(() -> rankk!(T, n, n), "rankk! $T"); guarded(() -> chol!(T, n, 64), "chol! $T"); guarded(() -> lu!(T, n, n), "lu! $T")
    guarded(() -> trisolve!(T, n, 3), "trisolve! $T"); guarded(() -> banded!(T, n, 3), "banded! $T"); guarded(() -> indefinite!(T, n, 3), "indefinite! $T")
    guarded(() -> qr!(T, n, n, n), "qr! $T"); guarded(() -> qr!(T, 2n, n, 3), "qr! $T")
    guarded(() -> svd!(T, 300, 300), "svd! $T"); guarded(() -> bidiag!(T, 300), "bidiag! $T"); guarded(() -> symeig!(T, 300), "symeig! $T")
    guarded(() -> eig!(T, 300), "eig! $T"); guarded(() -> geneig!(T, 200), "geneig! $T"); guarded(() -> gsvd!(T, 150, 150, 150), "gsvd! $T")
    return
end

# ── The whole table ─────────────────────────────────────────────────────────────────────────────────
# A part is an element type or layout and a group, and runs in a process of its own: a process that has
# compiled every entry for every element type is large, and the parts can run side by side.
const PARTS = (
    ("$T $g" for T in ("Float64", "ComplexF64", "Float32", "ComplexF32", "Dual", "views") for g in ("blas", "solve", "qr", "svd", "eigen", "pencil"))...,
    ("$T forms" for T in ("Float64", "ComplexF64", "Float32", "ComplexF32", "Dual"))..., ("$T C" for T in BLAS_TYPES)...,
)

threads!(n) = (nt = P.set_num_threads(n); WHERE[] = "$nt thread(s)"; nt)

function run_part!(part)
    what, group = split(part); GROUP[] = group
    Random.seed!(1); threads!(1)
    i = findfirst(T -> string(T) == what, BLAS_TYPES)
    if group == "forms"
        T = isnothing(i) ? D1 : BLAS_TYPES[i]
        guarded(() -> alternating!(T, 150, 40), "alternating!")
        guarded(() -> returns_new!(T, VIEW_N), "returns_new!")
    elseif group == "C"
        T = BLAS_TYPES[i]
        c_install!()
        sweep(n) = (guarded(() -> c_blas!(T, n), "c_blas! $T"); guarded(() -> c_lapack!(T, n), "c_lapack! $T"))
        foreach(sweep, (5, 40, 150))
        threads!(4)
        sweep(300)
    elseif what == "Dual"
        foreach(n -> native!(D1, n), (5, 40, 150))
        native!(D3, VIEW_N)
    elseif what == "views"
        for (l, T) in ((:view, Float64), (:view, ComplexF64), (:strided, Float64))
            LAYOUT[] = l
            native!(T, VIEW_N)
        end
    else
        T = BLAS_TYPES[i]
        foreach(n -> native!(T, n), (5, 40, 150))
        T === Float64 && guarded(() -> promote!(VIEW_N), "promote!")
        large!(T)
        threads!(4) > 1 && large!(T)
    end
    return
end

# What a child process found, one record per line.
function child(part, out)
    run_part!(part)
    open(out, "w") do io
        for r in ROWS
            println(io, join(("R", r.bytes, r.noise, r.pool, r.what, replace(r.note, r"\s+" => " ")), '\t'))
        end
        foreach(h -> println(io, "H\t", h), HIT)
        foreach(((f, T),) -> println(io, "X\t", f, '\t', T), REJECTED)
        foreach(c -> println(io, "C\t", c), C_HIT)
    end
    return
end

# Runs the parts, three at a time, and collects their records in `ROWS`, `HIT`, `REJECTED` and `C_HIT`.
function run!(parts = PARTS; log = false)
    foreach(empty!, (ROWS, HIT, REJECTED, C_HIT))
    asyncmap(parts; ntasks = 3) do part
        out = tempname()
        code = "include($(repr(@__FILE__))); NoallocTable.child($(repr(part)), $(repr(out)))"
        # Under coverage Julia ignores the native code of the package image and compiles every function again.
        cmd = `$(Base.julia_cmd()) --code-coverage=none --startup-file=no -t 4 --project=$(Base.active_project()) -e $code`
        t = @elapsed run(pipeline(addenv(cmd, "PUREBLAS_MT_ALL_THREADS" => "1"); stderr = log ? stderr : devnull))
        rows = Row[]
        for l in eachline(out)
            x = split(l, '\t')
            x[1] == "R" ? push!(rows, Row(x[5], parse(Int, x[2]), parse(Int, x[3]), x[4] == "true", x[6])) :
                x[1] == "H" ? push!(HIT, x[2]) : x[1] == "X" ? push!(REJECTED, (x[2], x[3])) : push!(C_HIT, x[2])
        end
        rm(out)
        append!(ROWS, rows)
        log && (println(rpad(part, 24), round(Int, t), " s, ", length(rows), " calls"); show_violations(rows); flush(stdout))
    end
    return ROWS
end

# The public functions that are not numerical entry points.
const NOT_NUMERIC = ("tune!", "borrow!")

public_methods() = [
    m for nm in names(P; all = true) if endswith(string(nm), "!") && !startswith(string(nm), r"[_#]") && isdefined(P, nm)
        for f in (getfield(P, nm),) if f isa Function && !(string(nm) in NOT_NUMERIC)
        for m in methods(f, P)
]
unmeasured() = sort!(setdiff(unique(map(string, public_methods())), HIT))
# The element type of a C entry is that of its arrays; a complex entry may also have real ones.
function c_type(name)
    types = collect(only(methods(centry(name))).sig.parameters)
    return first(T for T in (ComplexF64, ComplexF32, Float64, Float32) if Ptr{T} in types)
end
unmeasured_c(Ts = BLAS_TYPES) = sort!([n for n in first.(P._LBT_REGISTRARS) if c_type(n) in Ts && !(n in C_HIT)])
violations(rows = ROWS) = filter(r -> !iszero(r.bytes), rows)
describe(r) = string(r.bytes < 0 ? "THREW" : "$(r.bytes) B", "  ", r.what, "  ", r.note, r.noise > 0 ? "  (control window: $(r.noise) B)" : "")
show_violations(rows) = foreach(r -> println("    ", describe(r)), violations(rows))

control() = SM.allocated_bytes(n -> Vector{Float64}(undef, n), (1000,)).bytes

# `main("Float64 blas", "Float64 C")` runs these two parts.
function main(parts...)
    println("PureBLAS strict_checks=", P._STRICT_CHECKS, "  Julia ", VERSION, "  ", Sys.CPU_NAME)
    t = @elapsed run!(isempty(parts) ? PARTS : parts; log = true)
    v = violations()
    um, uc = isempty(parts) ? (unmeasured(), unmeasured_c()) : (String[], String[])
    foreach(m -> println("NO CASE  ", m), um)
    foreach(m -> println("NO CASE  C ", m), uc)
    byname = Dict{String, Vector{String}}()
    foreach(((f, T),) -> push!(get!(byname, f, String[]), T), REJECTED)
    println("no method for: ", join(("$k($(join(sort(ts), ",")))" for (k, ts) in sort!(collect(byname))), " "))
    println("$(length(ROWS)) measured calls, $(length(v)) not 0 bytes, $(count(r -> r.pool, ROWS)) used the pool, control $(control()) bytes, $(round(Int, t)) s")
    return isempty(v) && isempty(um) && isempty(uc) ? 0 : 1
end

# ── For noalloc_tests.jl ────────────────────────────────────────────────────────────────────────────
function test_part(part)
    run!((part,))
    bad = map(describe, violations())
    isempty(bad) || @error "calls that allocate or throw:\n" * join(bad, "\n")
    @test isempty(bad)
    @test !isempty(ROWS)
    what, group = split(part)
    if group == "C"
        T = BLAS_TYPES[findfirst(T -> string(T) == what, BLAS_TYPES)]
        uc = unmeasured_c((T,)); isempty(uc) || @error "C entries without a case: $(join(uc, " "))"
        @test isempty(uc)
    end
    # The pool ran in the threaded rows of these parts and in none of the others, so the threaded rows are
    # not serial calls.
    if group == "C" || (group == "blas" && what in map(string, BLAS_TYPES))
        @test any(r -> r.pool && !startswith(r.what, "1 thread(s)"), ROWS)
    end
    @test !any(r -> r.pool && startswith(r.what, "1 thread(s)"), ROWS)
    return
end

# The public methods that no part of the table calls. The cases of the smallest size are built, and only
# the methods they dispatch to are recorded.
function test_coverage()
    foreach(empty!, (ROWS, HIT, REJECTED)); Random.seed!(1)
    DRY[] = true
    try
        for T in (BLAS_TYPES..., D1)
            native!(T, 5)
            guarded(() -> returns_new!(T, 5), "returns_new!")
        end
    finally
        DRY[] = false
    end
    foreach(r -> println(describe(r)), ROWS)
    @test isempty(ROWS)                                  # no operand failed to build
    um = unmeasured(); isempty(um) || @error "methods without a case:\n" * join(um, "\n")
    @test isempty(um)
    @test all(n -> c_type(n) in BLAS_TYPES, first.(P._LBT_REGISTRARS))   # each C entry belongs to one C part
    return
end

end # module
